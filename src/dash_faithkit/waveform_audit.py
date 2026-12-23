"""End-to-end live-model DASH auditing directly on multichannel EEG / biosignal waveforms."""

from __future__ import annotations

import bisect
import collections
import contextlib
import copy
import ctypes
import dis
import enum
import gc
import io
import mmap
import opcode
import sys
import threading
import types
import typing
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

import numpy as np

from .core import _validate_finite_labels, dash_audit, dash_replacement_check
from .interventions import (
    SplineInterpolator,
    band_surrogate_multi,
    bandstop_multi,
    channel_mean_replace,
    channel_zero_mask,
    is_nonscalp_channel,
    reference_amplitude,
)
from .presets import CH_1020_19, IFCN_BANDS, infer_1020_regions

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

PredictFn = Callable[[np.ndarray], np.ndarray]
_VALID_INPUT_LAYOUTS = ("auto", "segment", "sequence")
_VALID_REGION_REPLACEMENTS = ("spherical_spline", "channel_mean")


def _merge_byte_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge half-open `[lo, hi)` byte intervals (`lo < hi`) into disjoint ranges."""
    clean = sorted((int(lo), int(hi)) for lo, hi in spans if int(hi) > int(lo))
    if not clean:
        return []
    merged = [clean[0]]
    for lo, hi in clean[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo < prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _any_interval_overlaps(
    merged_a: dict[tuple[str, int | None], list[tuple[int, int]]],
    spans_b: dict[tuple[str, int | None], list[tuple[int, int]]],
) -> bool:
    """Return True if any `[lo, hi)` byte range in `spans_b` overlaps any range in `merged_a`."""
    for dev_key, b_list in spans_b.items():
        a_list = merged_a.get(dev_key)
        if not a_list:
            continue
        starts = [iv[0] for iv in a_list]
        for lo, hi in b_list:
            if hi <= lo:
                continue
            idx = bisect.bisect_right(starts, lo) - 1
            if idx >= 0 and a_list[idx][1] > lo:
                return True
            if idx + 1 < len(a_list) and a_list[idx + 1][0] < hi:
                return True
    return False


def _ndarray_byte_bounds(arr: np.ndarray) -> tuple[int, int] | None:
    """Return exact `[lo, hi)` physical byte bounds of a NumPy array across NumPy 1.x and 2.x."""
    if arr.size <= 0 or arr.itemsize <= 0:
        return None
    ptr = int(arr.__array_interface__["data"][0])
    if ptr == 0:
        return None
    min_b = sum(
        (int(sz) - 1) * int(st)
        for sz, st in zip(arr.shape, arr.strides)
        if int(sz) > 1 and int(st) < 0
    )
    max_b = sum(
        (int(sz) - 1) * int(st)
        for sz, st in zip(arr.shape, arr.strides)
        if int(sz) > 1 and int(st) > 0
    )
    lo = ptr + min_b
    hi = ptr + max_b + int(arr.itemsize)
    return (lo, hi) if hi > lo else None


class _DummyCtypesStruct(ctypes.Structure):
    _fields_ = (("_probe_field", ctypes.c_int),)


_CTYPES_CDATA_BASE = ctypes.c_int.__mro__[-2]
_CTYPES_POINTER_BASE = ctypes.POINTER(ctypes.c_int).__base__
_CTYPES_CFUNCPTR_BASE = ctypes.CFUNCTYPE(None).__base__
_CTYPES_CFIELD_TYPE = type(_DummyCtypesStruct._probe_field)
_CTYPES_COMPOSITE_BASES = tuple(
    dict.fromkeys(
        cls
        for cls in (
            ctypes.Structure,
            ctypes.Union,
            ctypes.Structure.__base__,
            ctypes.Union.__base__,
        )
        if isinstance(cls, type) and cls is not _CTYPES_CDATA_BASE and cls is not object
    )
)

_PY_WEAKREF_GET_OBJECT = ctypes.pythonapi.PyWeakref_GetObject
_PY_WEAKREF_GET_OBJECT.argtypes = (ctypes.py_object,)
_PY_WEAKREF_GET_OBJECT.restype = ctypes.c_void_p

if sys.platform == "win32":

    class _Win32MemoryBasicInformation(ctypes.Structure):
        _fields_ = (
            ("BaseAddress", ctypes.c_void_p),
            ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", ctypes.c_ulong),
            ("PartitionId", ctypes.c_ushort),
            ("RegionSize", ctypes.c_size_t),
            ("State", ctypes.c_ulong),
            ("Protect", ctypes.c_ulong),
            ("Type", ctypes.c_ulong),
        )

    _WIN32_VIRTUAL_QUERY = ctypes.windll.kernel32.VirtualQuery
    _WIN32_VIRTUAL_QUERY.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(_Win32MemoryBasicInformation),
        ctypes.c_size_t,
    )
    _WIN32_VIRTUAL_QUERY.restype = ctypes.c_size_t
    _HAS_OS_VMA_QUERY = True
elif sys.platform.startswith("linux") and Path("/proc/self/maps").exists():
    _HAS_OS_VMA_QUERY = True
else:
    _HAS_OS_VMA_QUERY = False


def _pointer_is_shared_os_mapping(ptr: int) -> bool:
    """Return True if virtual address `ptr` resides in a non-copy-on-write shared OS file/section mapping."""
    if ptr <= 0:
        return False
    if sys.platform == "win32":
        mbi = _Win32MemoryBasicInformation()
        queried = _WIN32_VIRTUAL_QUERY(ctypes.c_void_p(ptr), ctypes.byref(mbi), ctypes.sizeof(mbi))
        # MEM_MAPPED == 0x40000; PAGE_WRITECOPY == 0x08, PAGE_EXECUTE_WRITECOPY == 0x80 (private COW)
        return bool(queried) and int(mbi.Type) == 0x40000 and (int(mbi.AllocationProtect) & 0x88) == 0
    if sys.platform.startswith("linux"):
        try:
            maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
        for line in maps_text.splitlines():
            parts = line.split(None, 2)
            if len(parts) < 2 or "-" not in parts[0]:
                continue
            lo_s, hi_s = parts[0].split("-", 1)
            try:
                lo_addr, hi_addr = int(lo_s, 16), int(hi_s, 16)
            except ValueError:
                continue
            if lo_addr <= ptr < hi_addr:
                return "s" in parts[1]
    return False


_CONSTRUCTOR_CLASS_METHODS = frozenset(
    {
        "__init__",
        "__new__",
        "__del__",
        "__copy__",
        "__deepcopy__",
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__setstate__",
        "__init_subclass__",
        "__class_getitem__",
    }
)

_IGNORED_CLASS_ATTRS = frozenset(
    {
        "__dict__",
        "__weakref__",
        "__doc__",
        "__module__",
        "__qualname__",
        "__annotations__",
        "__annotate__",
        "__annotate_func__",
        "__firstlineno__",
        "__static_attributes__",
        "__type_params__",
        "__parameters__",
        "__orig_bases__",
        "__match_args__",
        "__slots__",
        "_fields_",
        "_anonymous_",
        "_pack_",
        "_align_",
        "_swappedbytes_",
        *_CONSTRUCTOR_CLASS_METHODS,
        "_abc_impl",
        "__dataclass_fields__",
        "__dataclass_params__",
        "_member_names_",
        "_member_map_",
        "_value2member_map_",
        "_unhashable_values_",
        "_unhashable_values_map_",
        "_gnv_defined_",
    }
)


def _unwrap_weak_proxy(proxy_obj: Any) -> Any:
    """Dereference a `weakref` proxy via CPython's C API without invoking target dunders."""
    try:
        ptr = _PY_WEAKREF_GET_OBJECT(proxy_obj)
    except (ctypes.ArgumentError, ReferenceError, TypeError):
        return None
    if not ptr:
        return None
    obj = ctypes.cast(ptr, ctypes.py_object).value
    return None if obj is None else obj


def _ctypes_type_has_raw_pointer(ctype: Any, seen: set[Any] | None = None) -> bool:
    """Return True if a `ctypes` type or any base class in its MRO is or embeds a raw pointer."""
    if seen is None:
        seen = set()
    if ctype in seen or not isinstance(ctype, type):
        return False
    seen.add(ctype)
    ptr_bases = tuple(
        cls
        for cls in (
            _CTYPES_POINTER_BASE,
            _CTYPES_CFUNCPTR_BASE,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_wchar_p,
        )
        if isinstance(cls, type)
    )
    if ptr_bases and issubclass(ctype, ptr_bases):
        return True
    for base_cls in ctype.__mro__:
        if base_cls.__dict__.get("_type_") in ("P", "z", "Z", "O"):
            return True
    if issubclass(ctype, ctypes.Array):
        return _ctypes_type_has_raw_pointer(getattr(ctype, "_type_", None), seen)
    if _CTYPES_COMPOSITE_BASES and issubclass(ctype, _CTYPES_COMPOSITE_BASES):
        for base_cls in ctype.__mro__:
            raw_fields = base_cls.__dict__.get("_fields_")
            if isinstance(raw_fields, Sequence):
                for field_spec in raw_fields:
                    if len(field_spec) >= 2 and _ctypes_type_has_raw_pointer(field_spec[1], seen):
                        return True
            for attr_val in base_cls.__dict__.values():
                if isinstance(attr_val, _CTYPES_CFIELD_TYPE):
                    f_type = getattr(attr_val, "type", None)
                    if f_type is not None:
                        if _ctypes_type_has_raw_pointer(f_type, seen):
                            return True
                    else:
                        f_repr = repr(attr_val)
                        if any(
                            tok in f_repr
                            for tok in ("LP_", "c_void_p", "c_char_p", "c_wchar_p", "py_object", "CFunction")
                        ):
                            return True
                        try:
                            zero_inst = base_cls.from_buffer_copy(bytes(ctypes.sizeof(base_cls)))
                            sub_val = attr_val.__get__(zero_inst)
                        except (AttributeError, TypeError, ValueError):
                            sub_val = None
                        if isinstance(sub_val, _CTYPES_CDATA_BASE) and _ctypes_type_has_raw_pointer(
                            type(sub_val), seen
                        ):
                            return True
    return False


def _iter_user_slot_descriptors(cls_obj: type) -> list[types.MemberDescriptorType]:
    """Return user-defined `__slots__` member descriptors across `cls_obj.__mro__` (including mangled slots)."""
    descs: list[types.MemberDescriptorType] = []
    for b in cls_obj.__mro__:
        if b is object or b is _CTYPES_CDATA_BASE:
            continue
        b_mod = getattr(b, "__module__", "") or ""
        if b_mod in ("builtins", "ctypes", "_ctypes"):
            continue
        for val in b.__dict__.values():
            if isinstance(val, types.MemberDescriptorType):
                descs.append(val)
    return descs


_PURE_READONLY_BUILTINS = frozenset(
    {
        "len",
        "iter",
        "reversed",
        "enumerate",
        "zip",
        "map",
        "filter",
        "sum",
        "min",
        "max",
        "any",
        "all",
        "sorted",
        "list",
        "tuple",
        "set",
        "frozenset",
        "dict",
        "bool",
        "int",
        "float",
        "complex",
        "str",
        "bytes",
        "repr",
        "ascii",
        "hash",
        "id",
        "type",
        "isinstance",
        "issubclass",
        "callable",
        "hasattr",
        "abs",
        "round",
    }
)

_SCALAR_RETURNING_BUILTINS = frozenset(
    {
        "len",
        "any",
        "all",
        "bool",
        "int",
        "float",
        "complex",
        "str",
        "bytes",
        "repr",
        "ascii",
        "hash",
        "id",
        "type",
        "isinstance",
        "issubclass",
        "callable",
        "hasattr",
        "abs",
        "round",
    }
)

_FRESH_CONTAINER_BUILTINS = frozenset({"list", "dict", "set", "sorted"})

_READONLY_CAPTURED_METHODS = frozenset(
    {
        "get",
        "keys",
        "values",
        "items",
        "copy",
        "count",
        "index",
        "__getitem__",
        "__len__",
        "__contains__",
        "__iter__",
        "clone",
        "detach",
        "cpu",
        "numpy",
        "tolist",
        "item",
        "mean",
        "sum",
        "min",
        "max",
        "std",
        "var",
        "reshape",
        "view",
        "transpose",
        "permute",
        "contiguous",
        "float",
        "double",
        "long",
        "size",
        "dim",
        "numel",
    }
)

_SCALAR_OR_COPY_CAPTURED_METHODS = frozenset(
    {
        "copy",
        "count",
        "index",
        "__len__",
        "__contains__",
        "clone",
        "tolist",
        "item",
        "size",
        "dim",
        "numel",
    }
)

_FRESH_MUTATOR_METHODS = frozenset(
    {
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "clear",
        "sort",
        "reverse",
        "update",
        "setdefault",
        "popitem",
        "add",
        "discard",
    }
)

_INPLACE_BINOP_REPRS = frozenset(
    {"+=", "-=", "*=", "@=", "/=", "//=", "%=", "**=", "<<=", ">>=", "&=", "^=", "|="}
)

_PY310_BINARY_ARITH_OPS = frozenset(
    {
        "BINARY_POWER",
        "BINARY_MULTIPLY",
        "BINARY_MATRIX_MULTIPLY",
        "BINARY_FLOOR_DIVIDE",
        "BINARY_TRUE_DIVIDE",
        "BINARY_MODULO",
        "BINARY_ADD",
        "BINARY_SUBTRACT",
        "BINARY_LSHIFT",
        "BINARY_RSHIFT",
        "BINARY_AND",
        "BINARY_XOR",
        "BINARY_OR",
    }
)

_PY310_INPLACE_OPS = frozenset(
    {
        "INPLACE_POWER",
        "INPLACE_MULTIPLY",
        "INPLACE_MATRIX_MULTIPLY",
        "INPLACE_FLOOR_DIVIDE",
        "INPLACE_TRUE_DIVIDE",
        "INPLACE_MODULO",
        "INPLACE_ADD",
        "INPLACE_SUBTRACT",
        "INPLACE_LSHIFT",
        "INPLACE_RSHIFT",
        "INPLACE_AND",
        "INPLACE_XOR",
        "INPLACE_OR",
    }
)


def _code_mutated_attr_names(code_obj: types.CodeType) -> set[str]:
    """Collect literal attribute names targeted by `STORE_ATTR`/`DELETE_ATTR` or literal `setattr`/`delattr`."""
    names: set[str] = set()
    stack = [code_obj]
    while stack:
        cur = stack.pop()
        instrs = list(dis.get_instructions(cur))
        for idx_i, instr in enumerate(instrs):
            if instr.opname in ("STORE_ATTR", "DELETE_ATTR") and isinstance(instr.argval, str):
                names.add(instr.argval)
            elif instr.argval in ("setattr", "delattr") and idx_i + 2 < len(instrs):
                # Only record literal string attribute names when the target is not local `self`
                target_in = instrs[idx_i + 1]
                name_in = instrs[idx_i + 2]
                if target_in.argval != "self" and isinstance(name_in.argval, str):
                    names.add(name_in.argval)
        for const_val in cur.co_consts:
            if isinstance(const_val, types.CodeType):
                stack.append(const_val)
    return names


def _captured_function_usage(
    fn_val: types.FunctionType,
    is_immutable_fn: Callable[[Any], bool],
    seen_fn_ids: frozenset[int] = frozenset(),
) -> tuple[bool, bool]:
    """Return `(may_mutate, may_return_captured)` when calling a closure-captured `FunctionType`."""
    fid = id(fn_val)
    if fid in seen_fn_ids:
        return True, True
    next_seen = seen_fn_ids | {fid}

    code_stack = [fn_val.__code__]
    while code_stack:
        cur_c = code_stack.pop()
        for ins_g in dis.get_instructions(cur_c):
            if ins_g.opname in ("STORE_GLOBAL", "DELETE_GLOBAL"):
                return True, True
        for sub_c in cur_c.co_consts:
            if isinstance(sub_c, types.CodeType):
                code_stack.append(sub_c)

    d_fn = getattr(fn_val, "__dict__", None)
    if isinstance(d_fn, Mapping) and d_fn:
        meta_keys = {
            "__wrapped__",
            "__module__",
            "__name__",
            "__qualname__",
            "__doc__",
            "__annotations__",
            "__annotate__",
            "__type_params__",
        }
        if any(k not in meta_keys for k in d_fn):
            return True, True

    may_ret_any = False
    if fn_val.__closure__:
        fvs = fn_val.__code__.co_freevars
        for idx_s, sub_cell in enumerate(fn_val.__closure__):
            sub_fv = fvs[idx_s] if idx_s < len(fvs) else ""
            if sub_fv in ("__class__", "__classdict__", "__classdictcell__"):
                continue
            sub_has = True
            try:
                sub_val = sub_cell.cell_contents
            except ValueError:
                sub_has = False
                sub_val = None
            m_s, r_s = _analyze_freevar_usage(
                fn_val.__code__,
                sub_fv,
                sub_val,
                sub_has,
                is_immutable_fn,
                seen_fn_ids=next_seen,
            )
            if m_s:
                return True, True
            if r_s:
                may_ret_any = True

    if fn_val.__defaults__ and any(not is_immutable_fn(v) for v in fn_val.__defaults__):
        # Mutable default args (unless numeric numpy array not mutated) could be mutated if body mutates param
        pass
    return False, may_ret_any


def _analyze_freevar_usage(
    code_obj: types.CodeType,
    fv_name: str,
    cell_val: Any,
    has_val: bool,
    is_immutable_fn: Callable[[Any], bool],
    escaping_methods: frozenset[str] = frozenset(),
    seen_fn_ids: frozenset[int] = frozenset(),
    init_dot0_tok: tuple[int, str, Any] | None = None,
    outer_cell_bindings: Mapping[str, tuple[int, str, Any]] | None = None,
) -> tuple[bool, bool]:
    """Return `(may_mutate, may_return_captured)` for freevar `fv_name` (or `escaping_methods` calls)."""
    if fv_name and not has_val:
        for ins in dis.get_instructions(code_obj):
            if ins.opname in ("STORE_DEREF", "DELETE_DEREF") and ins.argval == fv_name:
                return True, False
        for c_sub in code_obj.co_consts:
            if isinstance(c_sub, types.CodeType) and fv_name in c_sub.co_freevars:
                m_sub, r_sub = _analyze_freevar_usage(
                    c_sub, fv_name, cell_val, has_val, is_immutable_fn, escaping_methods
                )
                if m_sub:
                    return True, r_sub
        return False, False

    if fv_name and is_immutable_fn(cell_val):
        for ins in dis.get_instructions(code_obj):
            if ins.opname in ("STORE_DEREF", "DELETE_DEREF") and ins.argval == fv_name:
                return True, False
        for c_sub in code_obj.co_consts:
            if isinstance(c_sub, types.CodeType) and fv_name in c_sub.co_freevars:
                m_sub, _ = _analyze_freevar_usage(
                    c_sub, fv_name, cell_val, has_val, is_immutable_fn, escaping_methods
                )
                if m_sub:
                    return True, False
        return False, False

    captured_fn_pure = False
    captured_fn_returns_cap = False
    is_numeric_array_or_tensor = False
    if not fv_name:
        elems_immutable = False
        iter_is_readonly = True
    elif isinstance(cell_val, types.FunctionType):
        elems_immutable = False
        iter_is_readonly = False
        f_mut, f_ret = _captured_function_usage(cell_val, is_immutable_fn, seen_fn_ids)
        captured_fn_pure = not f_mut
        captured_fn_returns_cap = f_ret
    elif isinstance(cell_val, (list, tuple, set, frozenset)):
        elems_immutable = all(is_immutable_fn(el) for el in cell_val)
        iter_is_readonly = True
    elif isinstance(cell_val, dict):
        elems_immutable = all(is_immutable_fn(k) and is_immutable_fn(v) for k, v in cell_val.items())
        iter_is_readonly = True
    elif isinstance(cell_val, (bytes, bytearray)):
        elems_immutable = True
        iter_is_readonly = True
    elif isinstance(cell_val, np.ndarray):
        is_numeric_array_or_tensor = not cell_val.dtype.hasobject
        elems_immutable = is_numeric_array_or_tensor and cell_val.ndim == 1
        iter_is_readonly = True
    elif torch is not None and torch.is_tensor(cell_val):
        is_numeric_array_or_tensor = True
        elems_immutable = False
        iter_is_readonly = True
    else:
        elems_immutable = False
        iter_is_readonly = False

    nested_returning_codes: set[types.CodeType] = set()
    for c_sub in code_obj.co_consts:
        if isinstance(c_sub, types.CodeType) and (
            (not fv_name and escaping_methods) or (fv_name and fv_name in c_sub.co_freevars)
        ):
            m_sub, r_sub = _analyze_freevar_usage(
                c_sub, fv_name, cell_val, has_val, is_immutable_fn, escaping_methods, seen_fn_ids
            )
            if m_sub:
                return True, True
            if r_sub:
                nested_returning_codes.add(c_sub)

    clean_tok: tuple[int, str, Any] = (0, "VAL", None)
    captured_tok: tuple[int, str, Any] = (2, "CAPTURED", None)
    nb_ops_table = getattr(opcode, "_nb_ops", ())

    def _tok_is_direct_captured(tok: tuple[int, str, Any]) -> bool:
        return tok[0] == 2

    def _fresh_ids(tok: tuple[int, str, Any]) -> set[int]:
        if tok[1] == "FRESH" and isinstance(tok[2], int):
            return {tok[2]}
        if tok[1] == "FRESH_MULTI" and isinstance(tok[2], frozenset):
            return set(tok[2])
        return set()

    def _fresh_holds_captured(tok: tuple[int, str, Any], tainted_sites: set[int]) -> bool:
        return bool(_fresh_ids(tok) & tainted_sites)

    def _merge_tok(a: tuple[int, str, Any], b: tuple[int, str, Any]) -> tuple[int, str, Any]:
        if a == b:
            return a
        if a[1] == "METHOD" and b[1] == "METHOD" and a[2][1] == b[2][1]:
            mr = _merge_tok(a[2][0], b[2][0])
            return (mr[0], "METHOD", (mr, a[2][1]))
        if a[0] == 2 or b[0] == 2:
            return captured_tok
        if a[1] == "ITER_OF_CAPTURED" or b[1] == "ITER_OF_CAPTURED":
            return (1, "ITER_OF_CAPTURED", None)
        if b == clean_tok and a[0] == 0:
            return a
        if a == clean_tok and b[0] == 0:
            return b
        ids = _fresh_ids(a) | _fresh_ids(b)
        if ids and a[0] <= 1 and b[0] <= 1:
            return (1, "FRESH_MULTI", frozenset(ids))
        return clean_tok if (a[0] == 0 and b[0] == 0) else captured_tok

    try:
        bc = dis.Bytecode(code_obj)
        instrs = [ins for ins in bc if ins.opname not in ("CACHE", "EXTENDED_ARG")]
        offset_to_idx = {ins.offset: i for i, ins in enumerate(instrs)}
        if not instrs:
            return False, False

        states: dict[int, tuple[tuple[Any, ...], dict[str, Any], set[int]]] = {}
        init_locals: dict[str, Any] = {}
        if outer_cell_bindings:
            init_locals.update(outer_cell_bindings)
        n_params = code_obj.co_argcount + code_obj.co_posonlyargcount + code_obj.co_kwonlyargcount
        for idx_arg in range(n_params):
            if idx_arg < len(code_obj.co_varnames):
                vn = code_obj.co_varnames[idx_arg]
                if vn == ".0" and init_dot0_tok is not None:
                    init_locals[vn] = init_dot0_tok
                else:
                    init_locals[vn] = (0, "SELF", None) if idx_arg == 0 and vn in ("self", "cls") else clean_tok
        local_cellvars = frozenset(code_obj.co_cellvars)
        states[0] = ((), init_locals, set())
        worklist: list[int] = [0]
        may_return_cap = False

        def _propagate(
            target_idx: int, st_stack: list[Any], st_locals: dict[str, Any], st_sites: set[int]
        ) -> None:
            if target_idx < 0 or target_idx >= len(instrs):
                return
            stack_t = tuple(st_stack)
            prev = states.get(target_idx)
            if prev is None:
                states[target_idx] = (stack_t, dict(st_locals), set(st_sites))
                worklist.append(target_idx)
                return
            p_stack, p_locals, p_sites = prev
            changed = False
            if len(p_stack) != len(stack_t):
                m_len = max(len(p_stack), len(stack_t))
                pad_p = (clean_tok,) * (m_len - len(p_stack)) + p_stack
                pad_n = (clean_tok,) * (m_len - len(stack_t)) + stack_t
                merged_stack = tuple(_merge_tok(x, y) for x, y in zip(pad_p, pad_n))
                changed = True
            else:
                merged_stack = tuple(_merge_tok(x, y) for x, y in zip(p_stack, stack_t))
                if merged_stack != p_stack:
                    changed = True
            merged_locals = dict(p_locals)
            for k_l, v_l in st_locals.items():
                old_v = merged_locals.get(k_l)
                if old_v is None:
                    merged_locals[k_l] = v_l
                    changed = True
                else:
                    mv = _merge_tok(old_v, v_l)
                    if mv != old_v:
                        merged_locals[k_l] = mv
                        changed = True
            merged_sites = p_sites | st_sites
            if merged_sites != p_sites:
                changed = True
            if changed:
                states[target_idx] = (merged_stack, merged_locals, merged_sites)
                if target_idx not in worklist:
                    worklist.append(target_idx)

        for ex_entry in getattr(bc, "exception_entries", ()):
            h_idx = offset_to_idx.get(ex_entry.target)
            if h_idx is not None:
                h_depth = int(ex_entry.depth) + (2 if getattr(ex_entry, "lasti", False) else 1)
                states[h_idx] = ((clean_tok,) * h_depth, dict(init_locals), set())
                worklist.append(h_idx)

        def _pop_tok(st_cur: list[tuple[int, str, Any]]) -> tuple[int, str, Any]:
            return st_cur.pop() if st_cur else clean_tok

        steps = 0
        while worklist:
            steps += 1
            if steps > 20000:
                return True, True
            idx = worklist.pop()
            ins = instrs[idx]
            op = ins.opname
            cur_stack_t, cur_locals_orig, cur_sites_orig = states[idx]
            stack = list(cur_stack_t)
            loc = dict(cur_locals_orig)
            sites = set(cur_sites_orig)

            if op in ("RESUME", "NOP", "PRECALL", "KW_NAMES", "COPY_FREE_VARS", "MAKE_CELL"):
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("STORE_DEREF", "DELETE_DEREF"):
                if fv_name and ins.argval == fv_name:
                    return True, True
                if op == "STORE_DEREF":
                    v_sd = _pop_tok(stack)
                    if ins.argval in local_cellvars:
                        loc[ins.argval] = v_sd
                    elif _tok_is_direct_captured(v_sd) or _fresh_holds_captured(v_sd, sites):
                        return True, True
                elif ins.argval in local_cellvars:
                    loc.pop(ins.argval, None)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "LOAD_DEREF":
                if fv_name and ins.argval == fv_name:
                    stack.append(captured_tok)
                else:
                    stack.append(loc.get(ins.argval, clean_tok))
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "LOAD_CLOSURE":
                stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW"):
                stack.append(loc.get(ins.argval, clean_tok))
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "LOAD_FAST_AND_CLEAR":
                stack.append(loc.pop(ins.argval, clean_tok))
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"):
                v1, v2 = ins.argval
                stack.append(loc.get(v1, clean_tok))
                stack.append(loc.get(v2, clean_tok))
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("STORE_FAST", "STORE_FAST_MAYBE_NULL"):
                loc[ins.argval] = _pop_tok(stack)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "STORE_FAST_LOAD_FAST":
                s_nm, l_nm = ins.argval
                loc[s_nm] = _pop_tok(stack)
                stack.append(loc.get(l_nm, clean_tok))
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "STORE_FAST_STORE_FAST":
                s1, s2 = ins.argval
                loc[s1] = _pop_tok(stack)
                loc[s2] = _pop_tok(stack)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "DELETE_FAST":
                loc.pop(ins.argval, None)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("LOAD_CONST", "LOAD_SMALL_INT"):
                val_c = ins.argval
                if isinstance(val_c, types.CodeType) and val_c in nested_returning_codes:
                    stack.append((0, "RET_CAP_CODE", None))
                elif isinstance(val_c, types.CodeType) and val_c.co_varnames[:1] == (".0",):
                    stack.append((0, "COMP_CODE", val_c))
                else:
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "LOAD_GLOBAL":
                se_g = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                g_name = ins.argval
                tok_g = (
                    (0, "BUILTIN", g_name) if g_name in _PURE_READONLY_BUILTINS else (0, "GLOBAL", g_name)
                )
                for _ in range(se_g):
                    stack.append(tok_g)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "POP_TOP":
                _pop_tok(stack)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("COPY", "DUP_TOP"):
                k_cp = 1 if op == "DUP_TOP" else int(ins.argval)
                stack.append(stack[-k_cp] if len(stack) >= k_cp else clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "DUP_TOP_TWO":
                t2 = stack[-2] if len(stack) >= 2 else clean_tok
                t1 = stack[-1] if stack else clean_tok
                stack.extend((t2, t1))
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("SWAP", "ROT_TWO"):
                k_sw = 2 if op == "ROT_TWO" else int(ins.argval)
                if len(stack) >= k_sw:
                    stack[-1], stack[-k_sw] = stack[-k_sw], stack[-1]
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "ROT_THREE":
                if len(stack) >= 3:
                    stack[-3], stack[-2], stack[-1] = stack[-1], stack[-3], stack[-2]
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "ROT_FOUR":
                if len(stack) >= 4:
                    stack[-4], stack[-3], stack[-2], stack[-1] = (
                        stack[-1],
                        stack[-4],
                        stack[-3],
                        stack[-2],
                    )
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "ROT_N":
                k_rn = int(ins.argval)
                if k_rn >= 2 and len(stack) >= k_rn:
                    top_rn = stack.pop()
                    stack.insert(len(stack) - (k_rn - 1), top_rn)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("BUILD_LIST", "BUILD_SET", "BUILD_MAP", "BUILD_CONST_KEY_MAP"):
                se_b = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                n_pop_b = 1 - se_b
                popped_b = [_pop_tok(stack) for _ in range(max(0, n_pop_b))]
                f_tok = (0, "FRESH", ins.offset)
                if any(_tok_is_direct_captured(p) or _fresh_holds_captured(p, sites) for p in popped_b):
                    sites.add(ins.offset)
                stack.append(f_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("BUILD_TUPLE", "BUILD_SLICE", "BUILD_STRING"):
                se_t = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                n_pop_t = 1 - se_t
                popped_t = [_pop_tok(stack) for _ in range(max(0, n_pop_t))]
                if op == "BUILD_STRING":
                    stack.append(clean_tok)
                elif any(_tok_is_direct_captured(p) or _fresh_holds_captured(p, sites) for p in popped_t):
                    stack.append(captured_tok)
                else:
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("LIST_APPEND", "SET_ADD"):
                item_a = _pop_tok(stack)
                depth_a = int(ins.arg)
                target_a = stack[-depth_a] if len(stack) >= depth_a else captured_tok
                if _tok_is_direct_captured(target_a):
                    return True, True
                f_ids = _fresh_ids(target_a)
                if f_ids and (_tok_is_direct_captured(item_a) or _fresh_holds_captured(item_a, sites)):
                    sites.update(f_ids)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "MAP_ADD":
                val_m = _pop_tok(stack)
                key_m = _pop_tok(stack)
                depth_m = int(ins.arg)
                target_m = stack[-depth_m] if len(stack) >= depth_m else captured_tok
                if _tok_is_direct_captured(target_m):
                    return True, True
                f_ids = _fresh_ids(target_m)
                if f_ids and any(
                    _tok_is_direct_captured(p) or _fresh_holds_captured(p, sites) for p in (key_m, val_m)
                ):
                    sites.update(f_ids)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("LIST_EXTEND", "SET_UPDATE", "DICT_UPDATE", "DICT_MERGE"):
                src_e = _pop_tok(stack)
                depth_e = int(ins.arg)
                target_e = stack[-depth_e] if len(stack) >= depth_e else captured_tok
                if _tok_is_direct_captured(target_e):
                    return True, True
                if _tok_is_direct_captured(src_e) and not iter_is_readonly:
                    return True, True
                src_yields_cap = (_tok_is_direct_captured(src_e) and not elems_immutable) or (
                    _fresh_holds_captured(src_e, sites)
                )
                if src_yields_cap:
                    sites.update(_fresh_ids(target_e))
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "GET_ITER":
                src_it = _pop_tok(stack)
                if _tok_is_direct_captured(src_it):
                    if not iter_is_readonly:
                        return True, True
                    stack.append(clean_tok if elems_immutable else (1, "ITER_OF_CAPTURED", None))
                elif _fresh_holds_captured(src_it, sites):
                    stack.append((1, "ITER_OF_CAPTURED", None))
                else:
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "FOR_ITER":
                it_tok = stack[-1] if stack else clean_tok
                elem_tok = (
                    captured_tok
                    if (it_tok[1] == "ITER_OF_CAPTURED" or _tok_is_direct_captured(it_tok))
                    else clean_tok
                )
                _propagate(idx + 1, stack + [elem_tok], loc, sites)
                j_idx = offset_to_idx.get(ins.argval)
                if j_idx is not None:
                    se_for_jmp = dis.stack_effect(ins.opcode, ins.arg, jump=True)
                    st_for_jmp = list(stack)
                    for _ in range(max(0, -se_for_jmp)):
                        if st_for_jmp:
                            st_for_jmp.pop()
                    for _ in range(max(0, se_for_jmp)):
                        st_for_jmp.append(clean_tok)
                    _propagate(j_idx, st_for_jmp, loc, sites)
                continue

            if op in ("END_FOR", "POP_ITER"):
                se_ef = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                for _ in range(max(0, -se_ef)):
                    _pop_tok(stack)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "STORE_SUBSCR":
                _key_s = _pop_tok(stack)
                cont_s = _pop_tok(stack)
                val_s = _pop_tok(stack)
                _ = _key_s
                if _tok_is_direct_captured(cont_s):
                    return True, True
                f_ids = _fresh_ids(cont_s)
                if not f_ids and cont_s != clean_tok:
                    return True, True
                if f_ids and (_tok_is_direct_captured(val_s) or _fresh_holds_captured(val_s, sites)):
                    sites.update(f_ids)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "DELETE_SUBSCR":
                _pop_tok(stack)
                cont_d = _pop_tok(stack)
                if _tok_is_direct_captured(cont_d) or (not _fresh_ids(cont_d) and cont_d != clean_tok):
                    return True, True
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "STORE_ATTR":
                recv_sa = _pop_tok(stack)
                _val_sa = _pop_tok(stack)
                _ = _val_sa
                if _tok_is_direct_captured(recv_sa) or _fresh_holds_captured(recv_sa, sites):
                    return True, True
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "DELETE_ATTR":
                recv_da = _pop_tok(stack)
                if _tok_is_direct_captured(recv_da) or _fresh_holds_captured(recv_da, sites):
                    return True, True
                _propagate(idx + 1, stack, loc, sites)
                continue

            nb_name, nb_sym = (
                nb_ops_table[ins.arg]
                if (op == "BINARY_OP" and isinstance(ins.arg, int) and 0 <= ins.arg < len(nb_ops_table))
                else ("", ins.argrepr)
            )
            if op == "BINARY_SUBSCR" or (op == "BINARY_OP" and (nb_sym == "[]" or nb_name == "NB_SUBSCR")):
                _sub_k = _pop_tok(stack)
                sub_c = _pop_tok(stack)
                if _tok_is_direct_captured(sub_c):
                    stack.append(clean_tok if elems_immutable else captured_tok)
                elif _fresh_holds_captured(sub_c, sites):
                    stack.append(captured_tok)
                else:
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "BINARY_OP" or op in _PY310_BINARY_ARITH_OPS or op in _PY310_INPLACE_OPS:
                rhs_b = _pop_tok(stack)
                lhs_b = _pop_tok(stack)
                if nb_sym in _INPLACE_BINOP_REPRS or op in _PY310_INPLACE_OPS:
                    if _tok_is_direct_captured(lhs_b):
                        return True, True
                    f_ids = _fresh_ids(lhs_b)
                    if f_ids:
                        if (_tok_is_direct_captured(rhs_b) and not elems_immutable) or _fresh_holds_captured(
                            rhs_b, sites
                        ):
                            sites.update(f_ids)
                        stack.append(lhs_b)
                        _propagate(idx + 1, stack, loc, sites)
                        continue
                if any(_tok_is_direct_captured(p) or _fresh_holds_captured(p, sites) for p in (lhs_b, rhs_b)):
                    if elems_immutable or is_numeric_array_or_tensor:
                        stack.append(clean_tok)
                    else:
                        f_bin = (0, "FRESH", ins.offset)
                        sites.add(ins.offset)
                        stack.append(f_bin)
                else:
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"):
                se_la = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                if op in ("LOAD_ATTR", "LOAD_METHOD"):
                    recv_la = _pop_tok(stack)
                    n_push_la = 1 + se_la
                else:
                    recv_la = _pop_tok(stack)
                    _pop_tok(stack)
                    _pop_tok(stack)
                    n_push_la = 3 + se_la
                attr_nm = ins.argval
                if n_push_la == 2:
                    m_tok = (recv_la[0], "METHOD", (recv_la, attr_nm))
                    stack.append(m_tok)
                    stack.append(m_tok)
                else:
                    if attr_nm in escaping_methods:
                        stack.append((0, "RET_CAP_CALLABLE", None))
                    elif recv_la[1] == "GLOBAL" or (
                        _fresh_ids(recv_la)
                        and (attr_nm in _FRESH_MUTATOR_METHODS or attr_nm in _READONLY_CAPTURED_METHODS)
                    ):
                        stack.append((recv_la[0], "METHOD", (recv_la, attr_nm)))
                    elif _tok_is_direct_captured(recv_la) or _fresh_holds_captured(recv_la, sites):
                        stack.append(captured_tok)
                    else:
                        stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("CALL", "CALL_KW", "CALL_METHOD", "CALL_FUNCTION", "CALL_FUNCTION_KW"):
                se_c = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                n_pop_c = 1 - se_c
                popped_c = [_pop_tok(stack) for _ in range(max(0, n_pop_c))]
                popped_c.reverse()
                if op in ("CALL_KW", "CALL_FUNCTION_KW") and popped_c:
                    popped_c = popped_c[:-1]
                n_callee_slots = 1 if op in ("CALL_FUNCTION", "CALL_FUNCTION_KW") else 2
                callee_slots = popped_c[:n_callee_slots]
                arg_toks = popped_c[n_callee_slots:]
                callee = next((c for c in callee_slots if c != clean_tok), clean_tok)

                args_have_cap = any(
                    _tok_is_direct_captured(a) or _fresh_holds_captured(a, sites) for a in arg_toks
                )

                if callee[1] == "COMP_FN":
                    comp_c: types.CodeType = callee[2]
                    dot0_in = arg_toks[0] if arg_toks else clean_tok
                    outer_map = {
                        fv_c: (captured_tok if (fv_name and fv_c == fv_name) else loc.get(fv_c, clean_tok))
                        for fv_c in comp_c.co_freevars
                    }
                    c_mut, c_ret = _analyze_freevar_usage(
                        comp_c,
                        fv_name if fv_name in comp_c.co_freevars else "",
                        cell_val,
                        has_val,
                        is_immutable_fn,
                        escaping_methods,
                        seen_fn_ids,
                        init_dot0_tok=dot0_in,
                        outer_cell_bindings=outer_map,
                    )
                    if c_mut:
                        return True, True
                    dot0_yields_cap = dot0_in[1] == "ITER_OF_CAPTURED" or _tok_is_direct_captured(dot0_in)
                    if dot0_yields_cap:
                        for b_tok in outer_map.values():
                            sites.update(_fresh_ids(b_tok))
                    f_comp = (0, "FRESH", ins.offset)
                    if c_ret:
                        sites.add(ins.offset)
                    stack.append(f_comp)
                    _propagate(idx + 1, stack, loc, sites)
                    continue

                if callee[1] == "METHOD":
                    recv_m, m_name = callee[2]
                    if _tok_is_direct_captured(recv_m):
                        if m_name not in _READONLY_CAPTURED_METHODS:
                            return True, True
                        if args_have_cap and m_name not in (
                            "get",
                            "__getitem__",
                            "__contains__",
                            "count",
                            "index",
                        ):
                            return True, True
                        if m_name in _SCALAR_OR_COPY_CAPTURED_METHODS or elems_immutable:
                            stack.append(clean_tok)
                        else:
                            stack.append(captured_tok)
                    elif _fresh_ids(recv_m):
                        if (
                            m_name not in _FRESH_MUTATOR_METHODS
                            and m_name not in _READONLY_CAPTURED_METHODS
                            and (_fresh_holds_captured(recv_m, sites) or args_have_cap)
                        ):
                            return True, True
                        if m_name in ("extend", "update"):
                            if any(_tok_is_direct_captured(a) and not iter_is_readonly for a in arg_toks):
                                return True, True
                            if any(
                                (_tok_is_direct_captured(a) and not elems_immutable)
                                or _fresh_holds_captured(a, sites)
                                for a in arg_toks
                            ):
                                sites.update(_fresh_ids(recv_m))
                        elif args_have_cap:
                            sites.update(_fresh_ids(recv_m))
                        if m_name == "copy":
                            f_copy = (0, "FRESH", ins.offset)
                            if _fresh_holds_captured(recv_m, sites):
                                sites.add(ins.offset)
                            stack.append(f_copy)
                        elif _fresh_holds_captured(recv_m, sites) and m_name not in (
                            "count",
                            "index",
                            "__len__",
                        ):
                            stack.append(captured_tok)
                        else:
                            stack.append(clean_tok)
                    elif m_name in escaping_methods:
                        if args_have_cap:
                            return True, True
                        stack.append(captured_tok)
                    elif recv_m[1] == "GLOBAL" and (recv_m[2], m_name) in {
                        ("copy", "deepcopy"),
                        ("copy", "copy"),
                        ("torch", "tensor"),
                        ("np", "array"),
                        ("numpy", "array"),
                        ("np", "asarray"),
                        ("numpy", "asarray"),
                        ("math", "prod"),
                        ("math", "fsum"),
                    }:
                        pair_gm = (recv_m[2], m_name)
                        if pair_gm == ("copy", "deepcopy"):
                            stack.append(clean_tok)
                        elif pair_gm == ("copy", "copy"):
                            f_cp = (0, "FRESH", ins.offset)
                            if any(
                                (_tok_is_direct_captured(a) and not elems_immutable)
                                or _fresh_holds_captured(a, sites)
                                for a in arg_toks
                            ):
                                sites.add(ins.offset)
                            stack.append(f_cp)
                        elif elems_immutable or not args_have_cap:
                            stack.append(clean_tok)
                        else:
                            return True, True
                    else:
                        if args_have_cap:
                            return True, True
                        stack.append(clean_tok)
                elif callee[1] == "BUILTIN":
                    b_nm = callee[2]
                    if b_nm in _SCALAR_RETURNING_BUILTINS:
                        stack.append(clean_tok)
                    elif b_nm in _FRESH_CONTAINER_BUILTINS:
                        if any(_tok_is_direct_captured(a) and not iter_is_readonly for a in arg_toks):
                            return True, True
                        f_new = (0, "FRESH", ins.offset)
                        arg_yields_cap = any(
                            (_tok_is_direct_captured(a) and not elems_immutable)
                            or _fresh_holds_captured(a, sites)
                            for a in arg_toks
                        )
                        if arg_yields_cap:
                            sites.add(ins.offset)
                        stack.append(f_new)
                    else:
                        if any(_tok_is_direct_captured(a) and not iter_is_readonly for a in arg_toks):
                            return True, True
                        arg_yields_cap = any(
                            (_tok_is_direct_captured(a) and not elems_immutable)
                            or _fresh_holds_captured(a, sites)
                            for a in arg_toks
                        )
                        stack.append(captured_tok if arg_yields_cap else clean_tok)
                elif callee[1] == "RET_CAP_CALLABLE":
                    if args_have_cap:
                        return True, True
                    stack.append(captured_tok)
                elif _tok_is_direct_captured(callee) and captured_fn_pure and not args_have_cap:
                    stack.append(captured_tok if captured_fn_returns_cap else clean_tok)
                else:
                    if args_have_cap or _tok_is_direct_captured(callee):
                        return True, True
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "CALL_FUNCTION_EX":
                se_ex = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                n_pop_ex = 1 - se_ex
                popped_ex = [_pop_tok(stack) for _ in range(max(0, n_pop_ex))]
                if any(_tok_is_direct_captured(p) or _fresh_holds_captured(p, sites) for p in popped_ex):
                    return True, True
                stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "MAKE_FUNCTION":
                se_mf = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                n_pop_mf = 1 - se_mf
                popped_mf = [_pop_tok(stack) for _ in range(max(0, n_pop_mf))]
                comp_match = next((p[2] for p in popped_mf if p[1] == "COMP_CODE"), None)
                if comp_match is not None:
                    stack.append((0, "COMP_FN", comp_match))
                elif any(p[1] == "RET_CAP_CODE" for p in popped_mf):
                    stack.append((0, "RET_CAP_CALLABLE", None))
                elif any(_tok_is_direct_captured(p) or _fresh_holds_captured(p, sites) for p in popped_mf):
                    stack.append(captured_tok)
                else:
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op == "UNPACK_SEQUENCE":
                seq_u = _pop_tok(stack)
                cnt_u = int(ins.argval)
                if _tok_is_direct_captured(seq_u):
                    if not iter_is_readonly:
                        return True, True
                    el_u = clean_tok if elems_immutable else captured_tok
                elif _fresh_holds_captured(seq_u, sites):
                    el_u = captured_tok
                else:
                    el_u = clean_tok
                for _ in range(cnt_u):
                    stack.append(el_u)
                _propagate(idx + 1, stack, loc, sites)
                continue

            if op in ("RETURN_VALUE", "RETURN_GENERATOR"):
                ret_v = _pop_tok(stack)
                if _tok_is_direct_captured(ret_v) or _fresh_holds_captured(ret_v, sites):
                    may_return_cap = True
                continue

            if op == "RETURN_CONST":
                continue

            if op in ("RERAISE", "RAISE_VARARGS"):
                continue

            is_uncond_jmp = op in (
                "JUMP_FORWARD",
                "JUMP_BACKWARD",
                "JUMP_BACKWARD_NO_INTERRUPT",
                "JUMP_ABSOLUTE",
            )
            is_cond_jmp = isinstance(ins.argval, int) and ins.argval in offset_to_idx and not is_uncond_jmp
            if is_uncond_jmp:
                j_idx = offset_to_idx.get(ins.argval)
                if j_idx is not None:
                    _propagate(j_idx, stack, loc, sites)
                continue
            if is_cond_jmp:
                se_no = dis.stack_effect(ins.opcode, ins.arg, jump=False)
                se_jm = dis.stack_effect(ins.opcode, ins.arg, jump=True)
                st_jmp = list(stack)
                for _ in range(max(0, -se_jm)):
                    if st_jmp:
                        st_jmp.pop()
                for _ in range(max(0, se_jm)):
                    st_jmp.append(clean_tok)
                j_idx = offset_to_idx[ins.argval]
                _propagate(j_idx, st_jmp, loc, sites)

                for _ in range(max(0, -se_no)):
                    _pop_tok(stack)
                for _ in range(max(0, se_no)):
                    stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue

            se_gen = (
                dis.stack_effect(ins.opcode, ins.arg, jump=False)
                if ins.arg is not None
                else dis.stack_effect(ins.opcode, jump=False)
            )
            if op in ("CONTAINS_OP", "IS_OP", "COMPARE_OP", "TO_BOOL", "UNARY_NOT"):
                for _ in range(max(0, 1 - se_gen)):
                    _pop_tok(stack)
                stack.append(clean_tok)
                _propagate(idx + 1, stack, loc, sites)
                continue
            n_pop_g = max(0, -se_gen) + (1 if se_gen >= 0 else 0)
            n_push_g = n_pop_g + se_gen
            popped_g = [_pop_tok(stack) for _ in range(n_pop_g)]
            res_tok = (
                captured_tok
                if any(_tok_is_direct_captured(p) or _fresh_holds_captured(p, sites) for p in popped_g)
                else clean_tok
            )
            for _ in range(max(0, n_push_g)):
                stack.append(res_tok)
            _propagate(idx + 1, stack, loc, sites)

        return False, may_return_cap
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
        return True, True


def _enqueue_numpy_referents(arr_or_void: Any, queue: collections.deque[Any]) -> None:
    """Enqueue all Python objects stored inside an object or structured-object NumPy array or void scalar."""
    dt = getattr(arr_or_void, "dtype", None)
    if dt is None or not getattr(dt, "hasobject", False):
        return
    if isinstance(arr_or_void, np.void):
        if dt.names:
            for fname in dt.names:
                if dt.fields[fname][0].hasobject:
                    val = arr_or_void[fname]
                    if isinstance(val, (np.ndarray, np.void)):
                        _enqueue_numpy_referents(val, queue)
                    else:
                        queue.append(val)
        return
    if dt == object:
        for item in arr_or_void.flat:
            queue.append(item)
    elif dt.names:
        for fname in dt.names:
            if dt.fields[fname][0].hasobject:
                _enqueue_numpy_referents(arr_or_void[fname], queue)
    elif dt.subdtype is not None:
        sub_arr = np.asarray(arr_or_void)
        if sub_arr.dtype == object:
            for item in sub_arr.flat:
                queue.append(item)


@dataclass
class _TorchStateScan:
    keepalive: list[Any]
    mutable_ids: set[int]
    spans: dict[tuple[str, int | None], list[tuple[int, int]]]
    all_cells: set[int]
    writer_cells: set[int]
    closure_read_ids: set[int]
    closure_write_ids: set[int]
    enums: list[Any]
    user_classes: dict[int, type]


def _scans_share_state(
    scan_a: _TorchStateScan,
    scan_b: _TorchStateScan,
    *,
    a_is_caller: bool = False,
) -> bool:
    """Return True if two scanned model state graphs share mutable objects, writer cells, or memory."""
    return (
        bool(scan_a.mutable_ids & scan_b.mutable_ids)
        or bool(scan_a.all_cells & scan_b.writer_cells)
        or bool(scan_b.all_cells & scan_a.writer_cells)
        or bool(scan_a.closure_read_ids & scan_b.closure_write_ids)
        or bool(scan_b.closure_read_ids & scan_a.closure_write_ids)
        or (a_is_caller and bool(scan_a.closure_read_ids & scan_b.mutable_ids))
        or _any_interval_overlaps(scan_a.spans, scan_b.spans)
    )


def _merge_state_scans(scans: Sequence[_TorchStateScan]) -> _TorchStateScan:
    """Combine multiple state scans into a unified snapshot for cross-model isolation checks."""
    keep: list[Any] = []
    mut_ids: set[int] = set()
    all_c: set[int] = set()
    writer_c: set[int] = set()
    cl_read: set[int] = set()
    cl_write: set[int] = set()
    enums_all: list[Any] = []
    seen_enum_ids: set[int] = set()
    user_cls_all: dict[int, type] = {}
    raw_sp: dict[tuple[str, int | None], list[tuple[int, int]]] = collections.defaultdict(list)
    for sc in scans:
        keep.extend(sc.keepalive)
        mut_ids |= sc.mutable_ids
        all_c |= sc.all_cells
        writer_c |= sc.writer_cells
        cl_read |= sc.closure_read_ids
        cl_write |= sc.closure_write_ids
        for em_obj in sc.enums:
            if id(em_obj) not in seen_enum_ids:
                seen_enum_ids.add(id(em_obj))
                enums_all.append(em_obj)
        user_cls_all.update(sc.user_classes)
        for dkey, ivs in sc.spans.items():
            raw_sp[dkey].extend(ivs)
    merged_sp = {k: _merge_byte_intervals(v) for k, v in raw_sp.items() if v}
    return _TorchStateScan(
        keepalive=keep,
        mutable_ids=mut_ids,
        spans=merged_sp,
        all_cells=all_c,
        writer_cells=writer_c,
        closure_read_ids=cl_read,
        closure_write_ids=cl_write,
        enums=enums_all,
        user_classes=user_cls_all,
    )


def _collect_torch_state_identities(module: Any) -> _TorchStateScan:
    """Traverse the full reachable state graph of an `nn.Module` to collect mutable IDs and byte ranges."""
    assert torch is not None
    capsule_type = type(ctypes.pythonapi._Py_NoneStruct) if hasattr(ctypes.pythonapi, "_Py_NoneStruct") else ()
    _ = capsule_type
    pycapsule_cls = next(
        (
            type(v)
            for v in getattr(torch, "Tensor", object).__dict__.values()
            if type(v).__name__ == "PyCapsule"
        ),
        None,
    )
    descriptor_types = tuple(
        t
        for t in (
            types.MemberDescriptorType,
            types.GetSetDescriptorType,
            getattr(types, "MethodDescriptorType", None),
            getattr(types, "WrapperDescriptorType", None),
            getattr(types, "ClassMethodDescriptorType", None),
            getattr(types, "GenericAlias", None),
            typing.TypeVar,
            _CTYPES_CFIELD_TYPE,
            pycapsule_cls,
        )
        if isinstance(t, type)
    )
    exact_immutable_types = {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        range,
        slice,
        type(Ellipsis),
        type(NotImplemented),
    }
    subclass_immutable_types = (
        type,
        types.ModuleType,
        types.CodeType,
        np.number,
        np.bool_,
        torch.dtype,
        torch.device,
        torch.layout,
        torch.memory_format,
        torch.Size,
        *descriptor_types,
    )
    exact_path_types = {PurePath, Path, type(Path())}
    storage_types = tuple(
        t
        for t in (
            getattr(torch, "UntypedStorage", None),
            getattr(getattr(torch, "storage", None), "TypedStorage", None),
        )
        if isinstance(t, type)
    )
    uninit_tensor_cls = getattr(getattr(torch.nn, "parameter", None), "UninitializedTensorMixin", ())
    carg_type = type(ctypes.byref(ctypes.c_int()))

    visited: set[int] = set()
    visited_classes: set[int] = set()
    keepalive: list[Any] = []
    mutable_ids: set[int] = set()
    all_cells: set[int] = set()
    writer_cells: set[int] = set()
    closure_read_ids: set[int] = set()
    closure_write_ids: set[int] = set()
    enums_found: list[Any] = []
    user_classes: dict[int, type] = {}
    raw_spans: dict[tuple[str, int | None], list[tuple[int, int]]] = collections.defaultdict(list)
    cpu_key: tuple[str, int | None] = ("cpu", None)
    all_user_method_codes: list[types.CodeType] = []
    escaping_attr_cells: dict[str, list[tuple[int, Any]]] = collections.defaultdict(list)
    fn_attr_names: dict[int, set[str]] = collections.defaultdict(set)

    def _is_immutable_atom(val: Any) -> bool:
        t_val = type(val)
        return (
            t_val in exact_immutable_types
            or t_val in exact_path_types
            or isinstance(val, subclass_immutable_types)
        )

    def _record_closure_function(fn_obj: types.FunctionType, attr_names: Sequence[str] = ()) -> None:
        if fn_obj.__closure__:
            freevars = fn_obj.__code__.co_freevars
            for idx_c, cell in enumerate(fn_obj.__closure__):
                fv_name = freevars[idx_c] if idx_c < len(freevars) else ""
                if fv_name in ("__class__", "__classdict__", "__classdictcell__"):
                    continue
                cid = id(cell)
                keepalive.append(cell)
                all_cells.add(cid)
                has_val = True
                try:
                    c_val = cell.cell_contents
                except ValueError:
                    has_val = False
                    c_val = None
                may_mut, may_ret = _analyze_freevar_usage(
                    fn_obj.__code__,
                    fv_name,
                    c_val,
                    has_val,
                    _is_immutable_atom,
                )
                if may_mut:
                    mutable_ids.add(cid)
                    writer_cells.add(cid)
                    if has_val and not _is_immutable_atom(c_val):
                        closure_write_ids.add(id(c_val))
                        queue.append(c_val)
                elif has_val and not _is_immutable_atom(c_val):
                    keepalive.append(c_val)
                    closure_read_ids.add(id(c_val))
                    if may_ret:
                        if attr_names:
                            for a_nm in attr_names:
                                escaping_attr_cells[a_nm].append((cid, c_val))
                        else:
                            mutable_ids.add(cid)
                            writer_cells.add(cid)
                            closure_write_ids.add(id(c_val))
                            queue.append(c_val)
        if fn_obj.__defaults__:
            for def_val in fn_obj.__defaults__:
                queue.append(def_val)
        if fn_obj.__kwdefaults__:
            for kw_val in fn_obj.__kwdefaults__.values():
                queue.append(kw_val)
        d_fn = getattr(fn_obj, "__dict__", None)
        if isinstance(d_fn, Mapping) and d_fn:
            wrapper_meta_keys = {
                "__wrapped__",
                "__module__",
                "__name__",
                "__qualname__",
                "__doc__",
                "__annotations__",
                "__annotate__",
                "__type_params__",
            }
            if any(fk not in wrapper_meta_keys for fk in d_fn):
                mutable_ids.add(id(d_fn))
            for fn_attr_val in d_fn.values():
                queue.append(fn_attr_val)

    def _scan_class_callable(fn_obj: types.FunctionType, attr_name: str) -> set[str]:
        all_user_method_codes.append(fn_obj.__code__)
        _record_closure_function(fn_obj, (attr_name,))
        return _code_mutated_attr_names(fn_obj.__code__)

    def _enqueue_class_hierarchy_attrs(cls_obj: type) -> None:
        user_data_attr_owners: dict[str, type] = {}
        user_mutated_attrs: set[str] = set()
        for b_cls in cls_obj.__mro__:
            if b_cls in (object, type, enum.Enum):
                continue
            cls_mod = getattr(b_cls, "__module__", "") or ""
            is_framework_cls = cls_mod in ("builtins", "enum", "ctypes", "torch") or cls_mod.startswith(
                (
                    "torch.",
                    "numpy.",
                    "scipy.",
                    "collections",
                    "typing",
                    "abc",
                    "weakref",
                    "functools",
                    "_ctypes",
                    "_collections",
                    "_abc",
                    "_weakref",
                    "_io",
                    "_thread",
                    "_operator",
                    "_functools",
                )
            )
            is_enum_cls = issubclass(b_cls, enum.Enum)
            if not is_framework_cls and not is_enum_cls:
                user_classes[id(b_cls)] = b_cls
            first_visit = id(b_cls) not in visited_classes
            if first_visit:
                visited_classes.add(id(b_cls))

            for attr_k, attr_v in b_cls.__dict__.items():
                if attr_k in _IGNORED_CLASS_ATTRS:
                    continue
                if is_enum_cls and attr_k.startswith("_") and attr_k.endswith("_"):
                    continue
                if is_framework_cls and attr_k.startswith("_"):
                    continue
                if not is_framework_cls:
                    fn_candidates: list[types.FunctionType] = []
                    if isinstance(attr_v, types.FunctionType):
                        fn_candidates.append(attr_v)
                    elif isinstance(attr_v, (classmethod, staticmethod)) and isinstance(
                        attr_v.__func__, types.FunctionType
                    ):
                        fn_candidates.append(attr_v.__func__)
                    elif isinstance(attr_v, (property, types.DynamicClassAttribute)):
                        for p_fn in (attr_v.fget, attr_v.fset, attr_v.fdel):
                            if isinstance(p_fn, types.FunctionType):
                                fn_candidates.append(p_fn)
                    if fn_candidates:
                        for fn_c in fn_candidates:
                            if first_visit:
                                mutated = _scan_class_callable(fn_c, attr_k)
                            else:
                                mutated = _code_mutated_attr_names(fn_c.__code__)
                            user_mutated_attrs |= mutated
                        continue
                if isinstance(
                    attr_v,
                    (
                        types.FunctionType,
                        classmethod,
                        staticmethod,
                        property,
                        types.DynamicClassAttribute,
                        *descriptor_types,
                    ),
                ):
                    continue
                if (
                    attr_k == "__constants__"
                    and isinstance(attr_v, (list, tuple))
                    and all(isinstance(item, str) for item in attr_v)
                ):
                    continue
                if getattr(type(attr_v), "__module__", "") == "typing":
                    continue
                if not is_framework_cls and not is_enum_cls:
                    user_data_attr_owners.setdefault(attr_k, b_cls)
                if first_visit:
                    queue.append(attr_v)

        shared_written = set(user_data_attr_owners) & user_mutated_attrs
        for attr_name in shared_written:
            owner_cls = user_data_attr_owners[attr_name]
            mutable_ids.add(id(owner_cls))

    def _device_key(dev: Any) -> tuple[str, int | None]:
        dev_idx = None if dev.type == "cpu" else (0 if dev.index is None else int(dev.index))
        return (str(dev.type), dev_idx)

    def _check_cpu_not_shared_mapping(ptr_addr: int) -> None:
        if ptr_addr != 0 and _pointer_is_shared_os_mapping(ptr_addr):
            raise TypeError(
                "PyTorch nn.Module state contains a shared-memory or file-mapped storage that can "
                "alias across distinct virtual addresses; use private in-memory tensors instead."
            )

    def _record_storage_span(st: Any) -> None:
        if st.device.type == "meta":
            return
        st_ptr, st_nbytes = int(st.data_ptr()), int(st.nbytes())
        if st.device.type == "cpu":
            if _HAS_OS_VMA_QUERY:
                if st_nbytes > 0:
                    _check_cpu_not_shared_mapping(st_ptr)
            else:
                is_sh = getattr(st, "is_shared", None)
                if callable(is_sh) and bool(is_sh()):
                    raise TypeError(
                        "PyTorch nn.Module state contains a shared-memory or file-mapped storage that can "
                        "alias across distinct virtual addresses; use private in-memory tensors instead."
                    )
        if st_nbytes > 0 and st_ptr != 0:
            raw_spans[_device_key(st.device)].append((st_ptr, st_ptr + st_nbytes))

    def _record_tensor_spans(t: Any) -> None:
        if t.device.type == "meta":
            return
        if uninit_tensor_cls and isinstance(t, uninit_tensor_cls):
            return
        if t.layout != torch.strided:
            for sp_attr in (
                "_indices",
                "_values",
                "crow_indices",
                "ccol_indices",
                "row_indices",
                "col_indices",
                "values",
            ):
                fn_sp = getattr(t, sp_attr, None)
                if callable(fn_sp):
                    try:
                        queue.append(fn_sp())
                    except (RuntimeError, TypeError, ValueError):
                        pass
            return
        try:
            _record_storage_span(t.untyped_storage())
        except RuntimeError:
            pass
        if int(t.numel()) > 0:
            es = int(t.element_size())
            dp = int(t.data_ptr())
            if es > 0 and dp != 0:
                min_off = sum(
                    (int(sz) - 1) * int(sr)
                    for sz, sr in zip(t.shape, t.stride())
                    if int(sz) > 1 and int(sr) < 0
                )
                max_off = sum(
                    (int(sz) - 1) * int(sr)
                    for sz, sr in zip(t.shape, t.stride())
                    if int(sz) > 1 and int(sr) > 0
                )
                raw_spans[_device_key(t.device)].append((dp + min_off * es, dp + max_off * es + es))

    queue: collections.deque[Any] = collections.deque([module])
    while queue:
        obj = queue.popleft()
        oid = id(obj)
        if oid in visited or _is_immutable_atom(obj):
            continue
        if getattr(type(obj), "__module__", "") == "typing":
            continue
        visited.add(oid)
        keepalive.append(obj)

        if isinstance(obj, (classmethod, staticmethod)):
            queue.append(obj.__func__)
            continue

        if isinstance(obj, (property, types.DynamicClassAttribute)):
            for p_fn in (obj.fget, obj.fset, obj.fdel):
                if p_fn is not None:
                    queue.append(p_fn)
            continue

        if isinstance(obj, enum.Enum):
            enums_found.append(obj)
            _enqueue_class_hierarchy_attrs(type(obj))
            queue.append(obj.value)
            d_enum = getattr(obj, "__dict__", None)
            if isinstance(d_enum, Mapping):
                extra_enum_vals = [
                    ev
                    for ek, ev in d_enum.items()
                    if ek not in ("_name_", "_value_", "__objclass__", "_sort_order_")
                ]
                if extra_enum_vals:
                    mutable_ids.add(id(d_enum))
                    for ev in extra_enum_vals:
                        queue.append(ev)
            for s_desc in _iter_user_slot_descriptors(type(obj)):
                if s_desc.__name__ in ("_name_", "_value_"):
                    continue
                try:
                    s_val = s_desc.__get__(obj, type(obj))
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    continue
                mutable_ids.add(oid)
                if isinstance(s_val, types.FunctionType):
                    fn_attr_names[id(s_val)].add(s_desc.__name__)
                queue.append(s_val)
            continue

        if isinstance(obj, (tuple, frozenset)):
            _enqueue_class_hierarchy_attrs(type(obj))
            for item in obj:
                queue.append(item)
            d_tup = getattr(obj, "__dict__", None)
            if isinstance(d_tup, Mapping) and d_tup:
                for dk_t, dv_t in d_tup.items():
                    if isinstance(dk_t, str) and isinstance(dv_t, types.FunctionType):
                        fn_attr_names[id(dv_t)].add(dk_t)
                queue.append(d_tup)
            for s_desc in _iter_user_slot_descriptors(type(obj)):
                try:
                    s_val = s_desc.__get__(obj, type(obj))
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    continue
                if isinstance(s_val, types.FunctionType):
                    fn_attr_names[id(s_val)].add(s_desc.__name__)
                queue.append(s_val)
            continue

        if isinstance(obj, types.CellType):
            mutable_ids.add(oid)
            all_cells.add(oid)
            writer_cells.add(oid)
            try:
                c_inner = obj.cell_contents
                if not _is_immutable_atom(c_inner):
                    closure_write_ids.add(id(c_inner))
                queue.append(c_inner)
            except ValueError:
                pass
            continue

        if isinstance(obj, types.FunctionType):
            _record_closure_function(obj, tuple(fn_attr_names.get(oid, ())))
            continue

        if type(obj).__name__ in (
            "builtin_function_or_method",
            "method-wrapper",
            "method_descriptor",
            "wrapper_descriptor",
        ):
            self_obj = getattr(obj, "__self__", None)
            if self_obj is None or isinstance(self_obj, (types.ModuleType, type)):
                continue
            mutable_ids.add(oid)
            queue.append(self_obj)
            continue

        if isinstance(obj, weakref.ReferenceType):
            target = obj()
            if target is not None:
                queue.append(target)
            cb = getattr(obj, "__callback__", None)
            if cb is not None:
                queue.append(cb)
            continue

        if isinstance(obj, weakref.ProxyTypes):
            target_prx = _unwrap_weak_proxy(obj)
            if target_prx is not None:
                queue.append(target_prx)
            continue

        if (
            isinstance(obj, (mmap.mmap, np.memmap))
            or (isinstance(obj, io.IOBase) and not isinstance(obj, (io.BytesIO, io.StringIO)))
            or (getattr(type(obj), "__module__", "") or "").startswith("multiprocessing.")
        ):
            raise TypeError(
                "PyTorch nn.Module state contains a file-backed memory map, OS stream, or "
                "shared-memory handle (mmap, numpy.memmap, io.IOBase, or multiprocessing) "
                "that can alias across distinct virtual addresses; use in-memory arrays or tensors."
            )

        _enqueue_class_hierarchy_attrs(type(obj))
        mutable_ids.add(oid)

        if torch.is_tensor(obj):
            _record_tensor_spans(obj)
            for t_attr in ("_base", "grad", "grad_fn", "_backward_hooks", "_post_accumulate_grad_hooks"):
                t_val = getattr(obj, t_attr, None)
                if t_val is not None:
                    queue.append(t_val)
        elif storage_types and isinstance(obj, storage_types):
            _record_storage_span(obj)
            ust = getattr(obj, "_untyped_storage", None)
            if ust is not None:
                queue.append(ust)
        elif isinstance(obj, np.ndarray):
            if obj.base is not None:
                queue.append(obj.base)
            _enqueue_numpy_referents(obj, queue)
            bounds = _ndarray_byte_bounds(obj)
            if bounds is not None:
                if _HAS_OS_VMA_QUERY:
                    _check_cpu_not_shared_mapping(bounds[0])
                raw_spans[cpu_key].append(bounds)
        elif isinstance(obj, np.void):
            if obj.base is not None:
                queue.append(obj.base)
            _enqueue_numpy_referents(obj, queue)
            if not obj.dtype.hasobject:
                try:
                    mv_v = memoryview(obj)
                except TypeError:
                    mv_v = None
                if mv_v is not None:
                    if mv_v.nbytes > 0:
                        v_bounds = _ndarray_byte_bounds(np.asarray(mv_v))
                        if v_bounds is not None:
                            if _HAS_OS_VMA_QUERY:
                                _check_cpu_not_shared_mapping(v_bounds[0])
                            raw_spans[cpu_key].append(v_bounds)
                    mv_v.release()
        elif isinstance(obj, carg_type) or (
            isinstance(obj, _CTYPES_CDATA_BASE) and _ctypes_type_has_raw_pointer(type(obj))
        ):
            raise TypeError(
                "PyTorch nn.Module state contains an unbounded ctypes pointer whose accessible memory "
                "extent cannot be established; use a bounded tensor, NumPy array, or sized ctypes buffer."
            )
        elif isinstance(obj, _CTYPES_CDATA_BASE):
            c_addr = int(ctypes.addressof(obj))
            c_size = int(ctypes.sizeof(obj))
            if c_size > 0 and c_addr != 0:
                if _HAS_OS_VMA_QUERY:
                    _check_cpu_not_shared_mapping(c_addr)
                raw_spans[cpu_key].append((c_addr, c_addr + c_size))
            b_base_c = getattr(obj, "_b_base_", None)
            if b_base_c is not None:
                queue.append(b_base_c)
            c_objs = getattr(obj, "_objects", None)
            if c_objs is not None:
                queue.append(c_objs)
        else:
            try:
                mv = memoryview(obj)
            except TypeError:
                mv = None
            if mv is not None:
                if mv.obj is not None and id(mv.obj) != oid:
                    queue.append(mv.obj)
                if mv.nbytes > 0:
                    try:
                        mv_bounds = _ndarray_byte_bounds(np.asarray(mv))
                    except (BufferError, TypeError, ValueError):
                        mv_bounds = None
                    if mv_bounds is not None:
                        if _HAS_OS_VMA_QUERY:
                            _check_cpu_not_shared_mapping(mv_bounds[0])
                        raw_spans[cpu_key].append(mv_bounds)
                    elif mv.contiguous and not mv.readonly:
                        b_addr = int(ctypes.addressof(ctypes.c_char.from_buffer(mv)))
                        if _HAS_OS_VMA_QUERY:
                            _check_cpu_not_shared_mapping(b_addr)
                        raw_spans[cpu_key].append((b_addr, b_addr + int(mv.nbytes)))
                mv.release()

        if hasattr(obj, "next_functions"):
            var_t = getattr(obj, "variable", None)
            if var_t is not None:
                queue.append(var_t)
            nf = getattr(obj, "next_functions", None)
            if nf is not None:
                queue.append(nf)
            for attr_name in dir(obj):
                if attr_name.startswith("_saved_"):
                    try:
                        queue.append(getattr(obj, attr_name))
                    except (AttributeError, RuntimeError):
                        pass

        if isinstance(obj, torch.nn.Module):
            for child_mod in obj.children():
                queue.append(child_mod)
            for param in obj.parameters(recurse=False):
                queue.append(param)
            for buf in obj.buffers(recurse=False):
                queue.append(buf)

        d_attr = getattr(obj, "__dict__", None)
        if isinstance(d_attr, Mapping) and d_attr:
            for dk_a, dv_a in d_attr.items():
                if isinstance(dk_a, str) and isinstance(dv_a, types.FunctionType):
                    fn_attr_names[id(dv_a)].add(dk_a)
            queue.append(d_attr)
        for ref in gc.get_referents(obj):
            if not _is_immutable_atom(ref):
                queue.append(ref)
        for s_desc in _iter_user_slot_descriptors(type(obj)):
            try:
                s_val = s_desc.__get__(obj, type(obj))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue
            if isinstance(s_val, types.FunctionType):
                fn_attr_names[id(s_val)].add(s_desc.__name__)
            queue.append(s_val)

        if not queue and escaping_attr_cells and all_user_method_codes:
            promoted_attrs: list[str] = []
            for esc_attr in list(escaping_attr_cells):
                esc_set = frozenset((esc_attr,))
                if any(
                    _analyze_freevar_usage(m_code, "", None, False, _is_immutable_atom, esc_set)[0]
                    for m_code in all_user_method_codes
                ):
                    promoted_attrs.append(esc_attr)
            for p_attr in promoted_attrs:
                for p_cid, p_cval in escaping_attr_cells.pop(p_attr, ()):
                    mutable_ids.add(p_cid)
                    writer_cells.add(p_cid)
                    closure_write_ids.add(id(p_cval))
                    queue.append(p_cval)

    merged_spans = {k: _merge_byte_intervals(v) for k, v in raw_spans.items() if v}
    return _TorchStateScan(
        keepalive=keepalive,
        mutable_ids=mutable_ids,
        spans=merged_spans,
        all_cells=all_cells,
        writer_cells=writer_cells,
        closure_read_ids=closure_read_ids,
        closure_write_ids=closure_write_ids,
        enums=enums_found,
        user_classes=user_classes,
    )


def _normalize_torch_logits(
    logits: Any,
    batch_len: int,
    input_is_sequence: bool,
    seq_len: int,
) -> np.ndarray:
    """Convert PyTorch output logits to batch-invariant float64 numpy scores without collapsing binary outputs."""
    assert torch is not None
    t = logits.detach()
    if not input_is_sequence:
        if t.ndim == 0 and batch_len == 1:
            return t.to(torch.float64).reshape(1).cpu().numpy()
        if t.ndim == 1:
            if t.shape[0] != batch_len:
                raise ValueError(f"Expected predictor batch size {batch_len}, got output shape {tuple(t.shape)}.")
            return t.to(torch.float64).cpu().numpy()
        if t.ndim == 2:
            if t.shape[0] != batch_len:
                raise ValueError(f"Expected predictor batch size {batch_len}, got output shape {tuple(t.shape)}.")
            if t.shape[1] == 1:
                return t.squeeze(-1).to(torch.float64).cpu().numpy()
            if t.shape[1] >= 2:
                return torch.log_softmax(t.float(), dim=-1).to(torch.float64).cpu().numpy()
        raise ValueError(
            f"Unsupported segment predictor output shape {tuple(t.shape)} for batch size {batch_len}."
        )

    expected_epochs = batch_len * seq_len
    if t.ndim == 3 and t.shape[0] == batch_len and t.shape[1] == seq_len:
        if t.shape[2] == 1:
            return t.squeeze(-1).to(torch.float64).reshape(expected_epochs).cpu().numpy()
        if t.shape[2] >= 2:
            probs = torch.log_softmax(t.float(), dim=-1).to(torch.float64)
            return probs.reshape(expected_epochs, t.shape[2]).cpu().numpy()
    if t.ndim == 2 and t.shape == (batch_len, seq_len):
        return t.to(torch.float64).reshape(expected_epochs).cpu().numpy()
    if seq_len > 1 and t.ndim == 2 and t.shape[0] == expected_epochs:
        if t.shape[1] == 1:
            return t.squeeze(-1).to(torch.float64).cpu().numpy()
        if t.shape[1] >= 2:
            return torch.log_softmax(t.float(), dim=-1).to(torch.float64).cpu().numpy()
    if seq_len > 1 and t.ndim == 1 and t.shape[0] == expected_epochs:
        return t.to(torch.float64).cpu().numpy()
    raise ValueError(
        f"Unsupported sequence predictor output shape {tuple(t.shape)} for (B_seq={batch_len}, L={seq_len})."
    )


def _normalize_callable_scores(
    raw: np.ndarray,
    batch_len: int,
    input_is_sequence: bool,
    seq_len: int,
) -> np.ndarray:
    """Normalize callable predictor outputs for segment or sequence-to-epoch layouts."""
    arr = np.asarray(raw, dtype=np.float64)
    if not input_is_sequence:
        if arr.ndim == 0 and batch_len == 1:
            return arr.reshape(1)
        if arr.ndim == 1 and arr.shape[0] == batch_len:
            return arr
        if arr.ndim == 2 and arr.shape[0] == batch_len:
            if arr.shape[1] == 1:
                return arr[:, 0]
            if arr.shape[1] >= 2:
                return arr
        raise ValueError(
            f"Unsupported segment callable output shape {arr.shape} for batch size {batch_len}."
        )

    expected_epochs = batch_len * seq_len
    if arr.ndim == 3 and arr.shape[0] == batch_len and arr.shape[1] == seq_len:
        if arr.shape[2] == 1:
            return arr[:, :, 0].reshape(expected_epochs)
        if arr.shape[2] >= 2:
            return arr.reshape(expected_epochs, arr.shape[2])
    if arr.ndim == 2 and arr.shape == (batch_len, seq_len):
        return arr.reshape(expected_epochs)
    if seq_len > 1 and arr.ndim == 2 and arr.shape[0] == expected_epochs:
        if arr.shape[1] == 1:
            return arr[:, 0]
        if arr.shape[1] >= 2:
            return arr
    if seq_len > 1 and arr.ndim == 1 and arr.shape[0] == expected_epochs:
        return arr
    raise ValueError(
        f"Unsupported sequence callable output shape {arr.shape} for (B_seq={batch_len}, L={seq_len})."
    )


def _has_custom_deepcopy(cls_obj: type) -> bool:
    return any("__deepcopy__" in b.__dict__ for b in cls_obj.__mro__)


def _prepare_ctypes_deepcopy_memo(scan: _TorchStateScan) -> dict[int, Any]:
    """Pre-populate `deepcopy` memo for pointer-free `ctypes` and shared CPU buffer arenas."""
    memo: dict[int, Any] = {}
    cdata_pairs: list[tuple[Any, Any]] = []

    def _register_cdata(orig_c: Any, dup_c: Any) -> None:
        memo[id(orig_c)] = dup_c
        d_orig = getattr(orig_c, "__dict__", None)
        d_dup = getattr(dup_c, "__dict__", None)
        if isinstance(d_orig, dict) and isinstance(d_dup, dict):
            memo[id(d_orig)] = d_dup
        cdata_pairs.append((orig_c, dup_c))

    # Zero-sized ctypes structures have no backing byte span and are cloned standalone.
    for obj in scan.keepalive:
        if isinstance(obj, _CTYPES_CDATA_BASE) and not _has_custom_deepcopy(type(obj)):
            c_sz = int(ctypes.sizeof(obj))
            c_addr = int(ctypes.addressof(obj))
            if (c_sz <= 0 or c_addr <= 0) and id(obj) not in memo:
                _register_cdata(obj, type(obj).from_buffer_copy(obj))

    untyped_st_cls = getattr(torch, "UntypedStorage", None) if torch is not None else None
    uninit_t_cls = (
        getattr(getattr(torch.nn, "parameter", None), "UninitializedTensorMixin", ())
        if torch is not None
        else ()
    )
    raw_items: list[tuple[int, int, str, Any]] = []
    seen_item_ids: set[int] = set()
    seen_storage_cdatas: set[int] = set()

    def _add_candidate(item: Any) -> None:
        iid = id(item)
        if iid in seen_item_ids:
            return
        if isinstance(item, _CTYPES_CDATA_BASE):
            if _has_custom_deepcopy(type(item)):
                return
            sz = int(ctypes.sizeof(item))
            ad = int(ctypes.addressof(item))
            if sz > 0 and ad > 0:
                seen_item_ids.add(iid)
                raw_items.append((ad, ad + sz, "cdata", item))
        elif type(item) is bytearray and len(item) > 0:
            ad = int(ctypes.addressof(ctypes.c_char.from_buffer(item)))
            if ad > 0:
                seen_item_ids.add(iid)
                raw_items.append((ad, ad + len(item), "bytearray", item))
        elif type(item) is np.ndarray and not item.dtype.hasobject and item.size > 0 and item.itemsize > 0:
            bnds = _ndarray_byte_bounds(item)
            if bnds is not None:
                seen_item_ids.add(iid)
                raw_items.append((bnds[0], bnds[1], "ndarray", item))
            if item.base is not None:
                _add_candidate(item.base)
        elif isinstance(item, memoryview) and item.obj is not None:
            _add_candidate(item.obj)
        elif torch is not None and torch.is_tensor(item):
            if (uninit_t_cls and isinstance(item, uninit_t_cls)) or item.device.type != "cpu":
                return
            try:
                _add_candidate(item.untyped_storage())
            except (RuntimeError, TypeError, ValueError):
                pass
        elif untyped_st_cls is not None and isinstance(item, untyped_st_cls) and item.device.type == "cpu":
            st_nb = int(item.nbytes())
            st_dp = int(item.data_ptr())
            st_cd = int(getattr(item, "_cdata", iid))
            if st_nb > 0 and st_dp > 0 and st_cd not in seen_storage_cdatas:
                seen_item_ids.add(iid)
                seen_storage_cdatas.add(st_cd)
                raw_items.append((st_dp, st_dp + st_nb, "storage", item))

    for obj in scan.keepalive:
        _add_candidate(obj)

    if raw_items:
        # Merge overlapping physical CPU intervals into connected memory arenas.
        raw_items.sort(key=lambda t: (t[0], -t[1]))
        arenas: list[tuple[int, int, list[tuple[int, int, str, Any]]]] = []
        for lo, hi, kind, ref in raw_items:
            if arenas and lo < arenas[-1][1]:
                prev_lo, prev_hi, prev_members = arenas[-1]
                prev_members.append((lo, hi, kind, ref))
                arenas[-1] = (prev_lo, max(prev_hi, hi), prev_members)
            else:
                arenas.append((lo, hi, [(lo, hi, kind, ref)]))

        for arena_lo, arena_hi, members in arenas:
            has_cdata = any(m_kind == "cdata" for _, _, m_kind, _ in members)
            if not has_cdata and len(members) <= 1:
                continue
            arena_nbytes = arena_hi - arena_lo

            # Select or allocate a 64-byte phase-aligned cloned backing carrier for the entire arena.
            st_cover = next(
                (
                    m_ref
                    for m_lo, m_hi, m_kind, m_ref in members
                    if m_kind == "storage" and m_lo <= arena_lo and arena_hi <= m_hi
                ),
                None,
            )
            ba_exact = next(
                (
                    m_ref
                    for m_lo, m_hi, m_kind, m_ref in members
                    if m_kind == "bytearray" and m_lo == arena_lo and m_hi == arena_hi
                ),
                None,
            )
            cdata_exact = next(
                (
                    m_ref
                    for m_lo, m_hi, m_kind, m_ref in members
                    if m_kind == "cdata"
                    and m_lo == arena_lo
                    and m_hi == arena_hi
                    and getattr(m_ref, "_b_needsfree_", 1) != 0
                ),
                None,
            )

            dup_carrier: Any
            if ba_exact is not None:
                dup_ba = bytearray(ba_exact)
                memo[id(ba_exact)] = dup_ba
                dup_carrier = dup_ba
            elif cdata_exact is not None:
                dup_root_c = type(cdata_exact).from_buffer_copy(cdata_exact)
                _register_cdata(cdata_exact, dup_root_c)
                dup_carrier = dup_root_c
            elif st_cover is not None and torch is not None:
                dup_st = st_cover.__deepcopy__(memo)
                st_off = arena_lo - int(st_cover.data_ptr())
                dup_carrier = torch.asarray(dup_st, dtype=torch.uint8)[
                    st_off : st_off + arena_nbytes
                ].numpy()
            else:
                raw_block = np.empty(arena_nbytes + 64, dtype=np.uint8)
                raw_ptr = int(raw_block.__array_interface__["data"][0])
                pad = (arena_lo - raw_ptr) % 64
                aligned_view = raw_block[pad : pad + arena_nbytes]
                ctypes.memmove(int(aligned_view.__array_interface__["data"][0]), arena_lo, arena_nbytes)
                dup_carrier = aligned_view

            carrier_bytes_mv = memoryview(dup_carrier).cast("B")
            for m_lo, m_hi, m_kind, m_ref in members:
                if m_kind == "storage":
                    if torch is not None:
                        torch_memo = memo.setdefault("torch", {})
                        st_cd = m_ref._cdata
                        if st_cd not in torch_memo:
                            st_off = m_lo - arena_lo
                            st_len = m_hi - m_lo
                            sub_mv = carrier_bytes_mv[st_off : st_off + st_len]
                            torch_memo[st_cd] = torch.frombuffer(sub_mv, dtype=torch.uint8).untyped_storage()
                    continue
                if id(m_ref) in memo:
                    continue
                if m_kind == "cdata":
                    c_off = m_lo - arena_lo
                    dup_c = type(m_ref).from_buffer(dup_carrier, c_off)
                    _register_cdata(m_ref, dup_c)
                elif m_kind == "ndarray":
                    arr_ptr = int(m_ref.__array_interface__["data"][0])
                    arr_off = arr_ptr - arena_lo
                    dup_arr = np.ndarray(
                        shape=m_ref.shape,
                        dtype=m_ref.dtype,
                        buffer=carrier_bytes_mv,
                        offset=arr_off,
                        strides=m_ref.strides,
                    )
                    if not m_ref.flags.writeable:
                        dup_arr.flags.writeable = False
                    memo[id(m_ref)] = dup_arr

    for c_obj, dup_c in cdata_pairs:
        cls_c = type(c_obj)
        d_c = getattr(c_obj, "__dict__", None)
        dup_d = getattr(dup_c, "__dict__", None)
        if isinstance(d_c, Mapping) and d_c:
            if isinstance(dup_d, dict):
                for dk, dv in d_c.items():
                    dup_d[dk] = copy.deepcopy(dv, memo)
            else:
                for dk, dv in d_c.items():
                    object.__setattr__(dup_c, dk, copy.deepcopy(dv, memo))
        for s_desc in _iter_user_slot_descriptors(cls_c):
            try:
                s_val = s_desc.__get__(c_obj, cls_c)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue
            s_desc.__set__(dup_c, copy.deepcopy(s_val, memo))

    return memo


_ENUM_GUARD_LOCK = threading.RLock()
_ACTIVE_PROTECTED_ENUM_IDS: collections.Counter[int] = collections.Counter()
_ENUM_CLASS_GUARD_TABLE: dict[type, list[Any]] = {}


def _install_enum_class_guard(cls_e: type) -> None:
    """Install a refcounted `__setattr__`/`__delattr__` wrapper on `cls_e`."""
    entry = _ENUM_CLASS_GUARD_TABLE.get(cls_e)
    if entry is not None:
        entry[0] += 1
        return
    had_sa = "__setattr__" in cls_e.__dict__
    had_da = "__delattr__" in cls_e.__dict__
    real_sa = cls_e.__dict__["__setattr__"] if had_sa else object.__setattr__
    real_da = cls_e.__dict__["__delattr__"] if had_da else object.__delattr__

    def _wrapped_sa(self_e: Any, name: str, value: Any) -> None:
        with _ENUM_GUARD_LOCK:
            blocked = _ACTIVE_PROTECTED_ENUM_IDS.get(id(self_e), 0) > 0
        if blocked:
            raise TypeError(
                "PyTorch nn.Module attempted to mutate an Enum attribute sharing state with the "
                "caller's model during isolated evaluation."
            )
        real_sa(self_e, name, value)

    def _wrapped_da(self_e: Any, name: str) -> None:
        with _ENUM_GUARD_LOCK:
            blocked = _ACTIVE_PROTECTED_ENUM_IDS.get(id(self_e), 0) > 0
        if blocked:
            raise TypeError(
                "PyTorch nn.Module attempted to delete an Enum attribute sharing state with the "
                "caller's model during isolated evaluation."
            )
        real_da(self_e, name)

    _ENUM_CLASS_GUARD_TABLE[cls_e] = [1, had_sa, real_sa, had_da, real_da]
    cls_e.__setattr__ = _wrapped_sa  # type: ignore[method-assign]
    cls_e.__delattr__ = _wrapped_da  # type: ignore[method-assign]


def _uninstall_enum_class_guard(cls_e: type) -> None:
    """Decrement refcount and restore `cls_e` original `__setattr__`/`__delattr__` at depth 0."""
    entry = _ENUM_CLASS_GUARD_TABLE.get(cls_e)
    if entry is None:
        return
    entry[0] -= 1
    if entry[0] > 0:
        return
    _, had_sa, real_sa, had_da, real_da = _ENUM_CLASS_GUARD_TABLE.pop(cls_e)
    if had_sa:
        cls_e.__setattr__ = real_sa  # type: ignore[method-assign]
    elif "__setattr__" in cls_e.__dict__:
        delattr(cls_e, "__setattr__")
    if had_da:
        cls_e.__delattr__ = real_da  # type: ignore[method-assign]
    elif "__delattr__" in cls_e.__dict__:
        delattr(cls_e, "__delattr__")


@contextlib.contextmanager
def _guard_protected_enums(enum_objs: Sequence[Any]):
    """Re-entrantly block attribute writes/deletions on caller-referenced `Enum` singletons."""
    if not enum_objs:
        yield
        return
    target_ids = [id(em) for em in enum_objs]
    target_classes: list[type] = [enum.Enum]
    seen_cls: set[type] = {enum.Enum}
    for em in enum_objs:
        for b_cls in type(em).__mro__:
            if (
                b_cls not in seen_cls
                and isinstance(b_cls, type)
                and issubclass(b_cls, enum.Enum)
                and ("__setattr__" in b_cls.__dict__ or "__delattr__" in b_cls.__dict__)
            ):
                seen_cls.add(b_cls)
                target_classes.append(b_cls)

    with _ENUM_GUARD_LOCK:
        for eid in target_ids:
            _ACTIVE_PROTECTED_ENUM_IDS[eid] += 1
        for c_e in target_classes:
            _install_enum_class_guard(c_e)
    try:
        yield
    finally:
        with _ENUM_GUARD_LOCK:
            for eid in target_ids:
                _ACTIVE_PROTECTED_ENUM_IDS[eid] -= 1
                if _ACTIVE_PROTECTED_ENUM_IDS[eid] <= 0:
                    _ACTIVE_PROTECTED_ENUM_IDS.pop(eid, None)
            for c_e in reversed(target_classes):
                _uninstall_enum_class_guard(c_e)


_CLASS_GUARD_LOCK = threading.RLock()
_TRANSIENT_CLASS_DICT_KEYS = ("__annotations__", "__annotate__", "_abc_impl")
_THREAD_CLASS_GUARD_LOCAL = threading.local()
_OVERLAP_CLASS_COUNT = 0


@dataclass
class _ClassGuardToken:
    classes: tuple[type, ...]
    poisoned: bool = False


@dataclass
class _ClassBaselineEntry:
    baseline: dict[str, Any]
    active_tokens: list[_ClassGuardToken]


_ACTIVE_CLASS_GUARD_STATE: dict[type, _ClassBaselineEntry] = {}


def _snapshot_class_dict(cls_u: type) -> dict[str, Any]:
    return {k: v for k, v in cls_u.__dict__.items() if k not in _TRANSIENT_CLASS_DICT_KEYS}


def _class_dict_matches(cur: dict[str, Any], snap: dict[str, Any]) -> bool:
    return len(cur) == len(snap) and all(k in snap and cur[k] is snap[k] for k in cur)


def _restore_class_dict(cls_u: type, snap: dict[str, Any], cur: dict[str, Any]) -> None:
    for k_cur in list(cur):
        if k_cur not in snap:
            try:
                delattr(cls_u, k_cur)
            except (AttributeError, TypeError):
                pass
        elif cur[k_cur] is not snap[k_cur]:
            try:
                setattr(cls_u, k_cur, snap[k_cur])
            except (AttributeError, TypeError):
                pass
    for k_orig, v_orig in snap.items():
        if k_orig not in cur:
            try:
                setattr(cls_u, k_orig, v_orig)
            except (AttributeError, TypeError):
                pass


def _check_and_attribute_thread_token(tok: _ClassGuardToken) -> None:
    with _CLASS_GUARD_LOCK:
        for cls_u in tok.classes:
            entry = _ACTIVE_CLASS_GUARD_STATE.get(cls_u)
            if entry is None:
                continue
            cur = _snapshot_class_dict(cls_u)
            if not _class_dict_matches(cur, entry.baseline):
                _restore_class_dict(cls_u, entry.baseline, cur)
                tok.poisoned = True


def _thread_class_guard_profiler(frame: Any, event: str, arg: Any) -> None:
    if getattr(_THREAD_CLASS_GUARD_LOCAL, "in_hook", False):
        return
    _THREAD_CLASS_GUARD_LOCAL.in_hook = True
    try:
        if _OVERLAP_CLASS_COUNT > 0:
            toks: list[_ClassGuardToken] = getattr(_THREAD_CLASS_GUARD_LOCAL, "tokens", [])
            if toks:
                _check_and_attribute_thread_token(toks[-1])
        prev_prof = getattr(_THREAD_CLASS_GUARD_LOCAL, "prev_profile", None)
        if prev_prof is not None:
            prev_prof(frame, event, arg)
    finally:
        _THREAD_CLASS_GUARD_LOCAL.in_hook = False


@contextlib.contextmanager
def _guard_user_class_dicts(user_classes: Sequence[type]):
    """Transactionally snapshot and roll back any mutation to caller user-class dictionaries."""
    global _OVERLAP_CLASS_COUNT
    if not user_classes:
        yield
        return
    unique_classes: list[type] = []
    seen_cls: set[type] = set()
    for cls_u in user_classes:
        if cls_u not in seen_cls:
            seen_cls.add(cls_u)
            unique_classes.append(cls_u)

    token = _ClassGuardToken(classes=tuple(unique_classes))
    tok_list: list[_ClassGuardToken] | None = getattr(_THREAD_CLASS_GUARD_LOCAL, "tokens", None)
    if tok_list is None:
        tok_list = []
        _THREAD_CLASS_GUARD_LOCAL.tokens = tok_list
    if not tok_list:
        _THREAD_CLASS_GUARD_LOCAL.prev_profile = sys.getprofile()
        tok_list.append(token)
        sys.setprofile(_thread_class_guard_profiler)
    else:
        tok_list.append(token)

    with _CLASS_GUARD_LOCK:
        for cls_u in unique_classes:
            entry = _ACTIVE_CLASS_GUARD_STATE.get(cls_u)
            if entry is None:
                _ACTIVE_CLASS_GUARD_STATE[cls_u] = _ClassBaselineEntry(
                    baseline=_snapshot_class_dict(cls_u),
                    active_tokens=[token],
                )
            else:
                cur = _snapshot_class_dict(cls_u)
                if not _class_dict_matches(cur, entry.baseline):
                    _restore_class_dict(cls_u, entry.baseline, cur)
                    for prev_tok in entry.active_tokens:
                        prev_tok.poisoned = True
                entry.active_tokens.append(token)
        _OVERLAP_CLASS_COUNT = sum(
            1 for e_cur in _ACTIVE_CLASS_GUARD_STATE.values() if len(e_cur.active_tokens) > 1
        )
    try:
        yield
    finally:
        try:
            with _CLASS_GUARD_LOCK:
                for cls_u in unique_classes:
                    entry = _ACTIVE_CLASS_GUARD_STATE.get(cls_u)
                    if entry is None:
                        continue
                    entry.active_tokens = [t for t in entry.active_tokens if t is not token]
                    cur = _snapshot_class_dict(cls_u)
                    if not _class_dict_matches(cur, entry.baseline):
                        _restore_class_dict(cls_u, entry.baseline, cur)
                        token.poisoned = True
                    if not entry.active_tokens:
                        _ACTIVE_CLASS_GUARD_STATE.pop(cls_u, None)
                _OVERLAP_CLASS_COUNT = sum(
                    1 for e_cur in _ACTIVE_CLASS_GUARD_STATE.values() if len(e_cur.active_tokens) > 1
                )
        finally:
            cur_toks: list[_ClassGuardToken] = getattr(_THREAD_CLASS_GUARD_LOCAL, "tokens", [])
            if token in cur_toks:
                cur_toks.remove(token)
            if not cur_toks:
                prev_p = getattr(_THREAD_CLASS_GUARD_LOCAL, "prev_profile", None)
                _THREAD_CLASS_GUARD_LOCAL.prev_profile = None
                sys.setprofile(prev_p)
        if token.poisoned:
            raise TypeError(
                "PyTorch nn.Module mutated a class attribute sharing state with the caller's model "
                "during isolated evaluation."
            )


@contextlib.contextmanager
def _isolated_predictors(
    models: Sequence[Any],
    device: str = "cpu",
    input_scale: float = 1.0,
    input_is_sequence: bool = False,
    seq_len: int = 1,
):
    """Context manager that isolates callables / PyTorch `nn.Module` predictors across the full audit."""
    scale = float(input_scale)
    caller_scans: list[_TorchStateScan] = []
    per_item_scans: list[_TorchStateScan | None] = []
    for item in models:
        if torch is not None and isinstance(item, torch.nn.Module):
            sc = _collect_torch_state_identities(item)
            caller_scans.append(sc)
            per_item_scans.append(sc)
        elif callable(item):
            per_item_scans.append(None)
        else:
            raise TypeError(
                "Each predictor in predict_fns must be a callable `fn(X_batch)` or a `torch.nn.Module`."
            )

    combined_forbidden = _merge_state_scans(caller_scans) if caller_scans else None
    protected_enums = list(combined_forbidden.enums) if combined_forbidden is not None else []
    protected_classes = (
        list(combined_forbidden.user_classes.values()) if combined_forbidden is not None else []
    )

    with _guard_protected_enums(protected_enums):
        isolated_modules: list[Any | None] = []
        iso_scans: list[_TorchStateScan] = []

        for item, item_scan in zip(models, per_item_scans):
            if torch is not None and isinstance(item, torch.nn.Module):
                assert combined_forbidden is not None and item_scan is not None
                with _guard_user_class_dicts(protected_classes):
                    try:
                        ctypes_memo = _prepare_ctypes_deepcopy_memo(item_scan)
                        isolated = copy.deepcopy(item, ctypes_memo)
                    except Exception as exc:
                        raise TypeError(
                            "PyTorch nn.Module could not be deep-copied for isolated evaluation; "
                            "pass a pure callable `fn(batch_ndarray) -> scores` or a deepcopy-compatible "
                            "nn.Module so caller parameters, buffers, gradients, and device placement "
                            "are never mutated."
                        ) from exc
                if not isinstance(isolated, torch.nn.Module):
                    raise TypeError(
                        f"PyTorch nn.Module deepcopy returned {type(isolated).__name__} instead of an nn.Module."
                    )
                iso_scan = _collect_torch_state_identities(isolated)
                shares_with_caller = _scans_share_state(combined_forbidden, iso_scan, a_is_caller=True)
                shares_with_peer_copy = any(_scans_share_state(prev_sc, iso_scan) for prev_sc in iso_scans)
                if shares_with_caller or shares_with_peer_copy:
                    raise TypeError(
                        "PyTorch nn.Module deepcopy returned an object sharing submodules, mutable "
                        "attributes, tensors, gradients, or overlapping memory ranges with the caller's "
                        "model; isolated evaluation requires a completely independent copy."
                    )
                iso_scans.append(iso_scan)
                isolated_modules.append(isolated)
            else:
                isolated_modules.append(None)

        del caller_scans, per_item_scans, combined_forbidden, iso_scans

        wrapped: list[PredictFn] = []
        for item, isolated in zip(models, isolated_modules):
            if isolated is not None:
                assert torch is not None
                with _guard_user_class_dicts(protected_classes):
                    module = isolated.to(device)
                    module.eval()
                    for sub in module.modules():
                        if isinstance(sub, torch.nn.modules.dropout._DropoutNd):
                            sub.p = 0.0

                def _make_torch_fn(mod: Any) -> PredictFn:
                    def _predict_torch(batch: np.ndarray) -> np.ndarray:
                        b_len = int(batch.shape[0])
                        with _guard_user_class_dicts(protected_classes), torch.no_grad():
                            scaled = batch * scale if scale != 1.0 else batch
                            xb = torch.as_tensor(scaled, dtype=torch.float32, device=device)
                            logits = mod(xb)
                            if isinstance(logits, (tuple, list)):
                                logits = logits[0]
                            return _normalize_torch_logits(logits, b_len, input_is_sequence, seq_len)

                    return _predict_torch

                wrapped.append(_make_torch_fn(module))
            else:

                def _make_callable_fn(fn_raw: Any) -> PredictFn:
                    def _predict_callable(batch: np.ndarray) -> np.ndarray:
                        b_len = int(batch.shape[0])
                        scaled = batch * scale if scale != 1.0 else batch
                        return _normalize_callable_scores(fn_raw(scaled), b_len, input_is_sequence, seq_len)

                    return _predict_callable

                wrapped.append(_make_callable_fn(item))

        yield wrapped


def _batched_predict(fn: PredictFn, waveforms: np.ndarray, batch_size: int) -> np.ndarray:
    n = int(waveforms.shape[0])
    parts: list[np.ndarray] = []
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        # Pass an isolated batch copy so an in-place predictor cannot mutate shared evaluation arrays.
        batch_out = np.asarray(fn(waveforms[lo:hi].copy()), dtype=np.float64)
        if not np.all(np.isfinite(batch_out)):
            raise ValueError("Predictor returned non-finite (NaN or Inf) scores.")
        parts.append(batch_out)
    out = np.concatenate(parts, axis=0)
    if not np.all(np.isfinite(out)):
        raise ValueError("Predictor returned non-finite (NaN or Inf) scores.")
    if out.ndim == 1:
        out = np.column_stack([-out, out])
    elif out.ndim == 2 and out.shape[1] == 1:
        out = np.column_stack([-out[:, 0], out[:, 0]])
    return out


def _build_axis_operators(
    waveforms_cf: np.ndarray,
    axis: str,
    fs: float | None,
    bands: Mapping[str, tuple[float, float]] | None,
    channel_names: Sequence[str] | None,
    region_groups: Mapping[str, Sequence[str]] | None,
    check_replacement: bool,
    region_replacement: str,
    custom_xyz: Mapping[str, Sequence[float]] | None,
    surrogate_seed: int,
) -> tuple[
    list[str],
    list[Callable[[np.ndarray], np.ndarray]],
    str | None,
    list[Callable[[np.ndarray], np.ndarray]] | None,
    list[str],
]:
    n_ch = int(waveforms_cf.shape[1])
    if axis == "band":
        if fs is None:
            raise ValueError("Sampling rate `fs` (in Hz) is required when axis='band'.")
        bmap = dict(bands or IFCN_BANDS)
        fnames = list(bmap.keys())
        del_ops = [
            lambda x, rng_band=bmap[f]: bandstop_multi(x, [rng_band], fs=float(fs), n_channels=n_ch)
            for f in fnames
        ]
        if not check_replacement:
            return fnames, del_ops, None, None, []
        ref_amp = reference_amplitude(waveforms_cf, n_channels=n_ch)
        rep_ops = [
            lambda x, rng_band=bmap[f]: band_surrogate_multi(
                x,
                [rng_band],
                fs=float(fs),
                mode="refamp",
                ref_amp=ref_amp,
                surrogate_seed=surrogate_seed,
                n_channels=n_ch,
            )
            for f in fnames
        ]
        return fnames, del_ops, "reference_amplitude", rep_ops, []

    if axis == "region":
        if region_replacement not in _VALID_REGION_REPLACEMENTS:
            raise ValueError(
                f"region_replacement must be one of {_VALID_REGION_REPLACEMENTS}, got {region_replacement!r}."
            )
        if channel_names is None:
            if n_ch == len(CH_1020_19):
                ch_list = list(CH_1020_19)
            else:
                raise ValueError("`channel_names` must be provided when axis='region' and n_channels != 19.")
        else:
            ch_list = [str(c) for c in channel_names]
            if len(ch_list) != n_ch:
                raise ValueError(f"channel_names length ({len(ch_list)}) != waveforms channel count ({n_ch}).")
        ch_idx = {c: i for i, c in enumerate(ch_list)}
        rmap = dict(region_groups or infer_1020_regions(ch_list))
        fnames = list(rmap.keys())
        idx_groups = [[ch_idx[c] for c in rmap[f]] for f in fnames]
        del_ops = [lambda x, ii=ii: channel_zero_mask(x, ii, n_channels=n_ch) for ii in idx_groups]
        if not check_replacement:
            return fnames, del_ops, None, None, []

        if region_replacement == "channel_mean":
            rep_ops = [lambda x, ii=ii: channel_mean_replace(x, ii, n_channels=n_ch) for ii in idx_groups]
            return fnames, del_ops, "channel_mean", rep_ops, []

        spline = SplineInterpolator(ch_list, custom_xyz=custom_xyz)
        rep_ops = []
        ineligible_features: list[str] = []
        for fname, ii in zip(fnames, idx_groups):
            has_scalp_target = any(i in spline._row for i in ii)
            all_nonscalp = all(is_nonscalp_channel(ch_list[i]) and i not in spline._row for i in ii)
            if not has_scalp_target and all_nonscalp:
                # Non-scalp Reference/Mastoid units stay unchanged under spherical-spline replacement
                # and cannot pass spherical-spline cross-checking if supported by deletion.
                rep_ops.append(lambda x: x.copy())
                ineligible_features.append(fname)
            else:
                rep_ops.append(lambda x, ii=ii: spline(x, ii))
        return fnames, del_ops, "spherical_spline", rep_ops, ineligible_features

    raise ValueError(f"axis must be 'band' or 'region' (or pass custom_interventions), got {axis!r}.")


def _wrap_sequence_op(op: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Apply a channel-first `(N_seq, C, L, ...)` operator to `(N_seq, L, C, ...)` sequences."""

    def _seq_op(x_seq: np.ndarray) -> np.ndarray:
        x_cf = np.ascontiguousarray(np.swapaxes(x_seq, 1, 2))
        y_cf = np.asarray(op(x_cf), dtype=np.float32)
        return np.ascontiguousarray(np.swapaxes(y_cf, 1, 2))

    return _seq_op


def _apply_safe_op(op: Callable[[np.ndarray], np.ndarray], x_base: np.ndarray) -> np.ndarray:
    """Invoke `op` on a fresh mutable copy of `x_base` and validate shape and finiteness."""
    out = np.asarray(op(x_base.copy()), dtype=np.float32)
    if out.shape != x_base.shape:
        raise ValueError(f"Intervention changed waveform shape from {x_base.shape} to {out.shape}.")
    if not np.all(np.isfinite(out)):
        raise ValueError("Intervention produced non-finite (NaN or Inf) waveform values.")
    return out


def audit_waveforms(
    predict_fns: Any,
    waveforms: np.ndarray,
    labels: Sequence[int],
    subjects: Sequence[Any],
    *,
    axis: str = "band",
    fs: float | None = None,
    bands: Mapping[str, tuple[float, float]] | None = None,
    channel_names: Sequence[str] | None = None,
    region_groups: Mapping[str, Sequence[str]] | None = None,
    custom_interventions: Mapping[str, Callable[[np.ndarray], np.ndarray]] | None = None,
    check_replacement: bool = True,
    region_replacement: str = "spherical_spline",
    custom_xyz: Mapping[str, Sequence[float]] | None = None,
    input_layout: str = "auto",
    surrogate_seed: int = 0,
    batch_size: int = 128,
    device: str = "cpu",
    input_scale: float = 1.0,
    **audit_kwargs: Any,
) -> dict[str, Any]:
    """Audit one or more trained models end-to-end on held-out multichannel waveforms.

    Parameters
    ----------
    predict_fns:
        A single predictor (`callable(X_batch) -> scores` or `torch.nn.Module`) or a
        sequence of predictors (one per random training seed).
    waveforms:
        Held-out EEG / biosignal array of shape `(n_segments, n_channels, n_samples)`,
        `(n_segments, n_channels, n_patches, patch_samples)`, or 4D sequence-to-epoch
        `(n_sequences, seq_len, n_channels, epoch_samples)`.
    labels:
        0-indexed integer class labels `(n_segments,)` (or `(n_sequences * seq_len,)` for
        sequence-to-epoch inputs).
    subjects:
        Held-out subject (or recording) IDs matching `labels`.
    axis:
        `'band'` (Butterworth band-stop deletion + Fourier reference-amplitude replacement) or
        `'region'` (channel zero-masking + 3D spherical-spline or channel-mean replacement).
    custom_interventions:
        Optional `{feature_name: perturb_fn(X_batch) -> X_batch}` dictionary to audit user-defined
        counterfactual features (such as ICA components, time windows, or sensor subsets).
    region_replacement:
        `'spherical_spline'` (default, Perrin 1989 3D spline; raises if coordinates are missing)
        or `'channel_mean'` (explicit opt-in geometry-free channel-mean replacement).
    custom_xyz:
        Optional `{channel_name: (x, y, z)}` 3D sensor coordinates for custom scalp montages.
    input_layout:
        `'auto'`, `'segment'`, or `'sequence'` (for `(N_seq, L, C, T)` sequence-to-epoch models).
    """
    if input_layout not in _VALID_INPUT_LAYOUTS:
        raise ValueError(f"input_layout must be one of {_VALID_INPUT_LAYOUTS}, got {input_layout!r}.")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not np.isfinite(input_scale) or float(input_scale) == 0.0:
        raise ValueError(f"input_scale must be a finite non-zero float, got {input_scale}.")

    raw_w = waveforms.detach().cpu().numpy() if (torch is not None and torch.is_tensor(waveforms)) else np.asarray(waveforms)
    if not np.issubdtype(raw_w.dtype, np.number) or not np.all(np.isfinite(raw_w)):
        raise ValueError("waveforms contain non-finite (NaN or Inf) or non-numeric values.")
    with np.errstate(over="ignore"):
        X_base = np.array(raw_w, dtype=np.float32, copy=True)
    if not np.all(np.isfinite(X_base)):
        raise ValueError("waveforms contain values that overflow float32.")
    X_base.flags.writeable = False

    if X_base.ndim < 3:
        raise ValueError(
            f"waveforms must have shape (N, C, T), (N, C, S, P), or (N_seq, L, C, T), got {X_base.shape}."
        )

    y = _validate_finite_labels(labels)
    if len(subjects) != len(y):
        raise ValueError(f"subjects length ({len(subjects)}) != labels length ({len(y)}).")

    if input_layout == "sequence":
        if X_base.ndim < 4:
            raise ValueError(
                f"input_layout='sequence' requires at least 4D waveforms (N_seq, L, C, T), got {X_base.shape}."
            )
        is_sequence = True
    elif input_layout == "segment":
        is_sequence = False
    else:
        is_sequence = (
            X_base.ndim == 4
            and len(y) == X_base.shape[0] * X_base.shape[1]
            and len(y) != X_base.shape[0]
        )

    seq_len = int(X_base.shape[1]) if is_sequence else 1
    expected_n = int(X_base.shape[0]) * seq_len
    if len(y) != expected_n:
        raise ValueError(
            f"labels length ({len(y)}) does not match waveforms ({X_base.shape}) under "
            f"layout={'sequence' if is_sequence else 'segment'} (expected {expected_n})."
        )

    models = list(predict_fns) if isinstance(predict_fns, (list, tuple)) else [predict_fns]
    if not models:
        raise ValueError("predict_fns must contain at least one predictor.")

    if custom_interventions is not None:
        fnames = [str(f) for f in custom_interventions]
        if len(fnames) < 2:
            raise ValueError("DASH requires at least 2 candidate features in custom_interventions.")
        del_ops = [custom_interventions[f] for f in custom_interventions]
        rep_name, rep_ops, ineligible_features = None, None, []
    else:
        X_cf = np.ascontiguousarray(np.swapaxes(X_base, 1, 2)) if is_sequence else X_base
        X_cf.flags.writeable = False
        fnames, raw_del_ops, rep_name, raw_rep_ops, ineligible_features = _build_axis_operators(
            X_cf,
            axis=axis,
            fs=fs,
            bands=bands,
            channel_names=channel_names,
            region_groups=region_groups,
            check_replacement=check_replacement,
            region_replacement=region_replacement,
            custom_xyz=custom_xyz,
            surrogate_seed=surrogate_seed,
        )
        if len(fnames) < 2:
            raise ValueError("DASH requires at least 2 candidate features on an axis.")
        if is_sequence:
            del_ops = [_wrap_sequence_op(op) for op in raw_del_ops]
            rep_ops = [_wrap_sequence_op(op) for op in raw_rep_ops] if raw_rep_ops is not None else None
        else:
            del_ops = raw_del_ops
            rep_ops = raw_rep_ops

    with _isolated_predictors(
        models,
        device=device,
        input_scale=input_scale,
        input_is_sequence=is_sequence,
        seq_len=seq_len,
    ) as wrapped:
        # Evaluate baseline + K single-feature deletions once across all seeds
        perturbed_inputs = [X_base] + [_apply_safe_op(op, X_base) for op in del_ops]
        seed_tables = []
        for fn in wrapped:
            cond_scores = [
                _batched_predict(fn, x_cond, batch_size=int(batch_size)) for x_cond in perturbed_inputs
            ]
            seed_tables.append(np.stack(cond_scores, axis=0))  # (1 + K, N_eval, C_cls)
        scores_arr = np.stack(seed_tables, axis=0)  # (S, 1 + K, N_eval, C_cls)

        result = dash_audit(scores_arr, y, subjects, fnames, **audit_kwargs)
        result["axis"] = "custom" if custom_interventions is not None else axis
        result["meta"]["input_layout"] = "sequence" if is_sequence else "segment"

        if rep_ops is not None and rep_name is not None:
            rep_perturbed = [_apply_safe_op(op, X_base) for op in rep_ops]
            rep_tables = []
            for s_idx, fn in enumerate(wrapped):
                base_s = seed_tables[s_idx][0]
                rep_conds = [base_s] + [
                    _batched_predict(fn, x_rep, batch_size=int(batch_size)) for x_rep in rep_perturbed
                ]
                rep_tables.append(np.stack(rep_conds, axis=0))
            rep_scores = np.stack(rep_tables, axis=0)
            crossed_res = dash_replacement_check(
                scores_arr, rep_scores, y, subjects, fnames, **audit_kwargs
            )
            standalone_res = dash_audit(rep_scores, y, subjects, fnames, **audit_kwargs)

            is_ineligible = bool(
                result["decision"] == "supported"
                and result["supported_feature"] in ineligible_features
            )
            passed = bool(
                result["decision"] == "supported"
                and not is_ineligible
                and crossed_res["passed"]
            )
            standalone_passed = bool(
                result["decision"] == "supported"
                and not is_ineligible
                and standalone_res["decision"] == "supported"
                and standalone_res["supported_feature"] == result["supported_feature"]
            )
            rep_block: dict[str, Any] = {
                "operator": rep_name,
                "passed": passed,
                "result": crossed_res,
                "crossed_result": crossed_res,
                "standalone_passed": standalone_passed,
                "standalone_result": standalone_res,
            }
            if ineligible_features:
                rep_block["ineligible_features"] = list(ineligible_features)
            if is_ineligible:
                rep_block["ineligible_reason"] = "nonscalp_unit_ineligible_for_spherical_spline"
            result["replacement_check"] = rep_block

    return result

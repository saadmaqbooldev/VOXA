"""Unit tests for the import/export/resource extraction logic against controlled,
hand-built stand-ins for pefile's directory objects -- covering exact counts and
suspicious-keyword matching precisely, which a hand-crafted fixture PE without a
real import table (tests/fixtures/pe/) cannot exercise. The extraction logic's
behaviour on real files is separately verified by training/data/parity_audit.py
against 20 real Windows binaries (docs/parity_audit_report.md).
"""

from types import SimpleNamespace

from voxa.core.features.extractors import (
    extract_import_export_stats,
    extract_resource_and_signature,
)


class _FakePE:
    """Minimal stand-in exposing only the attributes extract_import_export_stats
    and extract_resource_and_signature actually read."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _import_entry(dll_name: str, function_names: list[str]):
    imports = [SimpleNamespace(name=name.encode("ascii")) for name in function_names]
    return SimpleNamespace(dll=dll_name.encode("ascii"), imports=imports)


def test_no_import_directory_is_real_zero():
    pe = _FakePE()
    result = extract_import_export_stats(pe)
    assert result["imported_dll_count"] == 0.0
    assert result["imported_function_count"] == 0.0
    assert result["suspicious_api_import_count"] == 0.0


def test_counts_dlls_and_functions_correctly():
    pe = _FakePE(
        DIRECTORY_ENTRY_IMPORT=[
            _import_entry("kernel32.dll", ["CreateFileA", "GetLastError"]),
            _import_entry("user32.dll", ["MessageBoxA"]),
        ]
    )
    result = extract_import_export_stats(pe)
    assert result["imported_dll_count"] == 2.0
    assert result["imported_function_count"] == 3.0


def test_suspicious_keyword_matching_is_case_insensitive():
    pe = _FakePE(
        DIRECTORY_ENTRY_IMPORT=[
            _import_entry(
                "advapi32.dll",
                ["CryptEncrypt", "cryptdecrypt", "RegularHarmlessFunction"],
            ),
        ]
    )
    result = extract_import_export_stats(pe)
    # CryptEncrypt and cryptdecrypt both match; the harmless one does not.
    assert result["suspicious_api_import_count"] == 2.0


def test_ransomware_shaped_import_profile():
    # A profile resembling real ransomware behaviour: mass file enumeration/
    # rewrite plus crypto calls, and shadow-copy sabotage.
    pe = _FakePE(
        DIRECTORY_ENTRY_IMPORT=[
            _import_entry(
                "kernel32.dll",
                ["FindFirstFileW", "FindNextFileW", "WriteFile", "DeleteFileW", "MoveFileW"],
            ),
            _import_entry("advapi32.dll", ["CryptEncrypt", "CryptAcquireContextW"]),
        ]
    )
    result = extract_import_export_stats(pe)
    assert result["imported_dll_count"] == 2.0
    assert result["imported_function_count"] == 7.0
    assert result["suspicious_api_import_count"] == 7.0  # every listed function matches


def test_exports_counted_when_present():
    pe = _FakePE(
        DIRECTORY_ENTRY_EXPORT=SimpleNamespace(
            symbols=[SimpleNamespace(name=b"DllMain"), SimpleNamespace(name=b"DllRegisterServer")]
        )
    )
    result = extract_import_export_stats(pe)
    assert result["exported_function_count"] == 2.0


def test_no_export_directory_is_real_zero():
    pe = _FakePE()
    result = extract_import_export_stats(pe)
    assert result["exported_function_count"] == 0.0


def test_resource_leaf_count_recurses_through_directories():
    # Three-level resource tree: type -> name -> language (the real Windows
    # resource directory shape), with 2 leaf data entries under one branch and
    # 1 under another -- total leaf count is 3, not the number of top-level types.
    leaf_a = SimpleNamespace()  # no .directory attribute -> is a leaf
    leaf_b = SimpleNamespace()
    leaf_c = SimpleNamespace()
    lang_dir_1 = SimpleNamespace(directory=SimpleNamespace(entries=[leaf_a, leaf_b]))
    lang_dir_2 = SimpleNamespace(directory=SimpleNamespace(entries=[leaf_c]))
    name_dir = SimpleNamespace(directory=SimpleNamespace(entries=[lang_dir_1, lang_dir_2]))

    pe = _FakePE(
        DIRECTORY_ENTRY_RESOURCE=SimpleNamespace(entries=[name_dir]),
        OPTIONAL_HEADER=SimpleNamespace(
            DATA_DIRECTORY=_make_data_directories(SimpleNamespace(Size=0))
        ),
    )
    result = extract_resource_and_signature(pe)
    assert result["resource_count"] == 3.0


def test_no_resource_directory_is_real_zero():
    security_dir = SimpleNamespace(Size=0)
    pe = _FakePE(
        OPTIONAL_HEADER=SimpleNamespace(DATA_DIRECTORY=_make_data_directories(security_dir))
    )
    result = extract_resource_and_signature(pe)
    assert result["resource_count"] == 0.0


def _make_data_directories(security_dir):
    import pefile

    directories = [SimpleNamespace(Size=0) for _ in range(16)]
    directories[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_SECURITY"]] = security_dir
    return directories


def test_signature_present_when_security_directory_nonempty():
    security_dir = SimpleNamespace(Size=1024)
    pe = _FakePE(
        OPTIONAL_HEADER=SimpleNamespace(DATA_DIRECTORY=_make_data_directories(security_dir))
    )
    result = extract_resource_and_signature(pe)
    assert result["signature_present"] == 1.0


def test_signature_absent_when_security_directory_empty():
    security_dir = SimpleNamespace(Size=0)
    pe = _FakePE(
        OPTIONAL_HEADER=SimpleNamespace(DATA_DIRECTORY=_make_data_directories(security_dir))
    )
    result = extract_resource_and_signature(pe)
    assert result["signature_present"] == 0.0

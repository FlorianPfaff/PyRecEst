"""Keep source and installed module resolution unambiguous."""

from pathlib import Path


def test_modules_do_not_share_their_import_name_with_a_package():
    root = Path(__file__).resolve().parents[1] / "src" / "pyrecest"
    collisions = []
    for module in root.rglob("*.py"):
        sibling = module.with_suffix("")
        # A Git symlink can be an ordinary file on Windows.
        if (
            sibling.is_file()
            or sibling.is_symlink()
            or (sibling / "__init__.py").is_file()
        ):
            collisions.append(str(module.relative_to(root)))
    assert not collisions, sorted(collisions)

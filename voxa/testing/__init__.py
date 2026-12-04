"""Test and UI-development support that ships with the package.

Separate from `tests/` on purpose: the roadmap's Phase 7 recommended assumption
is to "build the UI against a fake implementation" of the `ScanResult`
contract, so the fakes have to be importable from application code (a GUI
prototype, a doctest, a demo script), not just from the test tree.

Nothing here loads a model artifact, touches the network, or reads a real PE
file.
"""

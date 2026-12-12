"""Local web interface. Roadmap Chunk 10.4 (the optional local dashboard).

**Local only, and that is a security property rather than a limitation.** The
server binds to 127.0.0.1 and refuses to bind anywhere else. VOXA is pointed at
files chosen because they are suspected malware; a scanner reachable over a
network is a service that accepts malware uploads from strangers, which is a
different and much worse thing to operate. FR-7 also requires the pipeline to be
offline, and a listening socket on a public interface is the opposite of that.

The browser is the view; all analysis happens in this process, on this machine.
Nothing is uploaded anywhere, and FR-2 still holds by construction -- the scan
path is the same `voxa.services.scan_service` the CLI and desktop GUI use, and
`scripts/check_execution_guard.py` covers this package as part of `voxa/ui`.
"""

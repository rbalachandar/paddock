# paddock-box

The code-executing study (see `docs/report.md`). The agent loop runs inside a sandbox, creates agents through
code, and reaches the outside only through a host-side model proxy and a canary host. Built and tested against a MOCK model first.
`LocalFakeSandbox` runs scripted (our own) code in a subprocess and refuses to run anything unless the model is the mock.

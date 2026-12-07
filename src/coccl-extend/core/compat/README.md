# RCCL compatibility layer

This directory isolates every dependency on RCCL internal headers and struct
layouts (`comm.h`, `group.h`, `collectives.h`, `ncclComm` fields, private
symbols such as `ncclGroupDepth` and `ncclTransportP2pSetup`).

Current state (v0.1): the runtime still includes those headers directly, and
`coccl_rccl_version.h` only provides a compile-time version guard. The full
adapter (`rccl-2.22.3/adapter.cc`, `rccl-2.27/adapter.cc`, ...) is deferred
until a second RCCL version has to be supported.

When adding an adapter:

1. It is the only file allowed to include RCCL internal headers.
2. It exposes plain C/C++ structs (for example `cocclRcclCommInfo`) and
   functions; the rest of the runtime must not see RCCL internals.
3. Every supported version gets its own subdirectory plus a compile-time guard.
4. `prepare.sh` selects the adapter from `BASE` and refuses unknown versions.

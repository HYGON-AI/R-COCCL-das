# COCCL environment helper.
#
#   source /opt/coccl/env.sh                 # bundle layout (lib/, plugins/, cfg/)
#   source scripts/...                       # not used in the source tree
#
# The first argument may override the bundle root. COCCL_CONFIG_FILE can be set
# before sourcing to choose another profile.

_coccl_root=${1:-}
if [ -z "$_coccl_root" ]; then
  _coccl_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)
  if [ -d "$_coccl_dir/lib" ] && [ -d "$_coccl_dir/plugins" ]; then
    _coccl_root=$_coccl_dir
  else
    _coccl_root=$(dirname "$_coccl_dir")
  fi
fi

export COCCL_ROOT="$_coccl_root"
export LD_LIBRARY_PATH="$COCCL_ROOT/lib:$COCCL_ROOT/plugins:${LD_LIBRARY_PATH:-}"

export COCCL_ENABLE=${COCCL_ENABLE:-1}
export COCCL_BUFFER_BACKEND=${COCCL_BUFFER_BACKEND:-legacy}
export COCCL_CONFIG_FILE=${COCCL_CONFIG_FILE:-$COCCL_ROOT/cfg/2n8r-lossless.toml}

# Recommended on HCU; harmless elsewhere.
export HSA_FORCE_FINE_GRAIN_PCIE=${HSA_FORCE_FINE_GRAIN_PCIE:-1}

# NCCL_NCHANNELS_PER_PEER must be identical on every node.
export NCCL_NCHANNELS_PER_PEER=${NCCL_NCHANNELS_PER_PEER:-8}

unset _coccl_root _coccl_dir

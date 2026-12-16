# Source this to run the programs by hand: source scripts/env.sh
_E=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/experiments/env
export PATH="$_E/bin:$PATH" CC="$_E/bin/x86_64-conda-linux-gnu-gcc" CXX="$_E/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$_E/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PYTHONUNBUFFERED=1
unset _E

"""Execute submitted Python in the Box-managed interpreter."""

import json
import sys
import traceback

if __name__ == '__main__':
    request = json.load(sys.stdin)
    source = request['task']
    capture = request.get('capture', False)
    try:
        exec(compile(source, '<scheduled task>', 'exec'), {'__name__': '__main__'})
    except Exception:
        if not capture:
            raise
        print(traceback.format_exc()[-1600:])
        print('E')
    else:
        if capture:
            # Append status after subprocess output. The regular workload stays unchanged.
            print('P')

"""Execute submitted Python in the Box-managed interpreter."""

import json
import sys

if __name__ == '__main__':
    source = json.load(sys.stdin)['task']
    exec(compile(source, '<scheduled task>', 'exec'), {'__name__': '__main__'})

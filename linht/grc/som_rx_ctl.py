#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# som_rx (generated from som_rx.grc) run by linht-menu, with the audio
# filter edges changed while it runs: lines "lo HZ" and "hi HZ" on stdin.
# The arguments are those of som_rx: -m mode, -l low cut, -u high cut,
# -v gain. After the end of stdin it runs on until it is stopped.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from som_rx import som_rx, argument_parser  # noqa: E402


def main():
    o = argument_parser().parse_args()
    tb = som_rx(hi=o.hi, lo=o.lo, mode=o.mode, vol=o.vol)
    tb.start()
    for line in sys.stdin:
        w = line.split()
        if len(w) != 2 or w[0] not in ('lo', 'hi'):
            continue
        try:
            getattr(tb, 'set_' + w[0])(float(w[1]))
        except Exception as e:  # an edge past the other one, a bad number
            print('som_rx_ctl:', e, flush=True)
    tb.wait()


if __name__ == '__main__':
    main()

import csv
import sys
from collections import defaultdict

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = [
    'cpu_single_thread',
    'cpu_openmp',
    'gpu_v1_two_pass',
    'gpu_v2_packed_atomic',
    'gpu_v3_tile_binning'
]
LABELS = {
    'cpu_single_thread': 'CPU single thread',
    'cpu_openmp': 'CPU OpenMP',
    'gpu_v1_two_pass': 'GPU V1 two-pass',
    'gpu_v2_packed_atomic': 'GPU V2 packed atomic',
    'gpu_v3_tile_binning': 'GPU V3 tile binning'
}
COLORS = [
    '#8a8a8a',
    '#4d4d4d',
    '#e07b39',
    '#3a7dc9',
    '#3aa36b'
]


def main(path):
    with open(
        path,
        newline=''
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        sys.exit(f'Error after reading {path} with a message it has no rows, run the benchmark first')

    frame_ms = defaultdict(dict)

    for row in rows:
        key = (
            row['scene'],
            row['width'] + 'x' + row['height']
        )
        frame_ms[key][row['implementation']] = float(row['frame_ms'])

    keys = list(frame_ms.keys())
    implementations = [implementation for implementation in ORDER if any(implementation in frame_ms[key] for key in keys)]
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(
            max(
                10,
                len(keys) * 1.1
            ),
            9
        )
    )
    width = 0.8 / len(implementations)

    for panel, (axis, speedup) in enumerate(zip(
        axes,
        [
            False,
            True
        ]
    )):
        for n, implementation in enumerate(implementations):
            xs = []
            ys = []

            for x, key in enumerate(keys):
                ms = frame_ms[key].get(implementation)

                if ms is None:
                    continue

                if speedup:
                    base = frame_ms[key].get('cpu_single_thread')

                    if base is None:
                        continue

                    ys.append(base / ms)

                else:
                    ys.append(ms)

                xs.append(x + (n - (len(implementations) - 1) / 2) * width)

            axis.bar(
                xs,
                ys,
                width,
                label=LABELS.get(
                    implementation,
                    implementation
                ),
                color=COLORS[ORDER.index(implementation)]
            )

        axis.set_yscale('log')
        axis.set_xticks(range(len(keys)))
        axis.set_xticklabels(
            [f'{scene}\n{resolution}' for scene, resolution in keys],
            fontsize=8
        )
        axis.set_ylabel('Speedup over the CPU single thread (x, log scale)' if speedup else 'Frame time in milliseconds (log scale)')
        axis.grid(
            axis='y',
            which='both',
            alpha=0.25
        )

        if panel == 0:
            axis.legend(
                fontsize=8,
                ncol=len(implementations),
                loc='upper left'
            )

    figure.tight_layout()
    figure.savefig(
        'results.png',
        dpi=130
    )
    print('wrote results.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results.csv')
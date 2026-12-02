"""Keep class/block moments and combine histograms using their original class weights."""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Full final NPZ file')
    parser.add_argument('output', help='Destination for the reduced NPZ file')
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as source:
        classes = source['classes']
        weights = classes[:, 2].astype(float) * classes[:, 4].astype(float)
        retained = ['values', 'derivatives', 'classes', 'couplings', 'beads',
                    'guide_beads', 'refinement', 'samples', 'seed',
                    'samples_by_class', 'screen_strength', 'histwidth',
                    'bare_alpha_response']
        output = {name: source[name] for name in retained}
        output['histogram_weighted'] = np.einsum(
            'c,cbslh->bslh', weights, source['histogram'][:, :, :, :, 1])
        np.savez_compressed(args.output, **output)


if __name__ == '__main__':
    main()

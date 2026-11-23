"""Build SyRIP v1.1 (FiDIP training layout) from the two released zips.

Inputs are the extracted SyRIP.zip and syrip_for_train.zip folders; they are only read.

    python tools/syrip/build_syrip_v1_1.py \
        --syrip      <SyRIP.zip folder>          # annotations/<split>/..., images/{train,validate}_infant
        --for-train  <syrip_for_train.zip folder> # annotations/*.json, images/train_pre_infant
        --out        data/syrip_v1.1 [--link]

Output layout (what lib/dataset/syrip.py reads):
    annotations/person_keypoints_train_infant.json       200 real + 1000 synthetic, fixed labels
    annotations/person_keypoints_train_pre_infant.json   unchanged (domain-classifier pre-training)
    annotations/person_keypoints_validate_infant.json    Test100, deduplicated (96)
    annotations/person_keypoints_validate500_infant.json Test500, deduplicated (496)
    images/{train_infant,train_pre_infant,validate_infant,validate500_infant}/
    CHANGELOG.md, MANIFEST.md5, dedup_report.json, build_info.json

See tools/syrip/SyRIP_CHANGELOG.md for what changes relative to v1.0 and why.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup_train_test import dedup, hash_listed, md5_file  # noqa: E402
from fix_synthetic_labels import check_against_images, fix  # noqa: E402

VERSION = '1.1'
# Test100 and Test500 disagree on these two images; the validate500 labels are the
# corrected ones (visually checked), so both test sets use them in v1.1.
RELABEL_FROM_TEST500 = ['test83.jpg', 'test84.jpg']


def load(path):
    with open(path) as f:
        return json.load(f)


def relabel(d, source, file_names):
    """Replace the annotations of file_names in d with those from source."""
    src = {im['file_name']: im['id'] for im in source['images']}
    src_ann = {a['image_id']: a for a in source['annotations']}
    ids = {im['file_name']: im['id'] for im in d['images']}
    out = dict(d)
    out['annotations'] = list(d['annotations'])
    for fn in file_names:
        if ids[fn] != src[fn]:
            sys.exit('%s: image id differs between files' % fn)
        new = src_ann[src[fn]]
        out['annotations'] = [new if a['image_id'] == ids[fn] else a for a in out['annotations']]
    return out


def place_images(d, src_dir, dst_dir, link):
    os.makedirs(dst_dir)
    for im in d['images']:
        src, dst = os.path.join(src_dir, im['file_name']), os.path.join(dst_dir, im['file_name'])
        if link:
            os.link(src, dst)
        else:
            shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--syrip', required=True, help='extracted SyRIP.zip')
    p.add_argument('--for-train', required=True, help='extracted syrip_for_train.zip')
    p.add_argument('--out', required=True)
    p.add_argument('--link', action='store_true', help='hard-link images instead of copying')
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit('%s exists; refusing to overwrite' % a.out)

    S = lambda *x: os.path.join(a.syrip, *x)
    T = lambda *x: os.path.join(a.for_train, *x)
    sources = {
        'train_bad': T('annotations', 'person_keypoints_train_infant.json'),
        'train_good': S('annotations', '200R_1000S', 'person_keypoints_train_infant.json'),
        'train_pre': T('annotations', 'person_keypoints_train_pre_infant.json'),
        'test100': S('annotations', 'validate100', 'person_keypoints_validate_infant.json'),
        'test500': S('annotations', 'validate500', 'person_keypoints_validate_infant.json'),
    }
    train_img, test_img, pre_img = S('images', 'train_infant'), S('images', 'validate_infant'), \
        T('images', 'train_pre_infant')

    # 1. training labels
    train, replaced = fix(load(sources['train_bad']), load(sources['train_good']))
    print('train: replaced %d synthetic records' % replaced)

    # 2. test labels: Test100 takes the corrected test83/test84 labels from Test500
    test500 = load(sources['test500'])
    test100 = relabel(load(sources['test100']), test500, RELABEL_FROM_TEST500)

    # 3. drop test images that are byte-identical to training images
    train_hashes = hash_listed(train, train_img)
    test100, rm100, intra100 = dedup(train_hashes, test100, hash_listed(test100, test_img))
    test500, rm500, intra500 = dedup(train_hashes, test500, hash_listed(test500, test_img))
    print('test100: removed %d -> %d images' % (len(rm100), len(test100['images'])))
    print('test500: removed %d -> %d images' % (len(rm500), len(test500['images'])))

    splits = [  # (split name, json, image source dir)
        ('train_infant', train, train_img),
        ('train_pre_infant', load(sources['train_pre']), pre_img),
        ('validate_infant', test100, test_img),
        ('validate500_infant', test500, test_img),
    ]
    for name, d, src in splits:
        problems = check_against_images(d, src)
        if name == 'train_pre_infant':
            # Known v1.0 issue, shipped unchanged (see CHANGELOG): many keypoints/bboxes
            # do not belong to these images. Only file presence and size are enforced.
            print('train_pre_infant: %d images with out-of-image keypoints (known issue, kept)'
                  % len(problems))
            problems = check_against_images(d, src, keypoints=False)
        if problems:
            sys.exit('%s: %d problems, e.g. %s' % (name, len(problems), problems[:3]))

    # 4. write the dataset (only images listed in a json are copied; this drops the
    #    300 unlabelled real images in train_infant, 200 of which are Test500 copies)
    os.makedirs(os.path.join(a.out, 'annotations'))
    for name, d, src in splits:
        with open(os.path.join(a.out, 'annotations', 'person_keypoints_%s.json' % name), 'w') as f:
            json.dump(d, f)
        place_images(d, src, os.path.join(a.out, 'images', name), a.link)
        print('%s: %d images' % (name, len(d['images'])))

    # 5. verify: no train/test byte duplicates remain in the output
    out_train = hash_listed(train, os.path.join(a.out, 'images', 'train_infant'))
    for name in ('validate_infant', 'validate500_infant'):
        d = splits[[s[0] for s in splits].index(name)][1]
        left = set(out_train.values()) & set(hash_listed(d, os.path.join(a.out, 'images', name)).values())
        if left:
            sys.exit('%s still shares %d images with train' % (name, len(left)))

    shutil.copy2(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'SyRIP_CHANGELOG.md'),
                 os.path.join(a.out, 'CHANGELOG.md'))
    with open(os.path.join(a.out, 'dedup_report.json'), 'w') as f:
        json.dump(dict(test100=dict(removed=rm100, intra_test_duplicates_kept=intra100),
                       test500=dict(removed=rm500, intra_test_duplicates_kept=intra500)), f, indent=1)
    with open(os.path.join(a.out, 'build_info.json'), 'w') as f:
        json.dump(dict(version=VERSION, relabelled_from_test500=RELABEL_FROM_TEST500,
                       source_md5={k: md5_file(v) for k, v in sources.items()},
                       counts={name: len(d['images']) for name, d, _ in splits}), f, indent=1)

    # 6. checksum manifest of every file in the release
    lines = []
    for root, _, files in os.walk(a.out):
        for fn in sorted(files):
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, a.out).replace(os.sep, '/')
            if rel != 'MANIFEST.md5':
                lines.append('%s  %s' % (md5_file(path), rel))
    with open(os.path.join(a.out, 'MANIFEST.md5'), 'w', newline='\n') as f:
        f.write('\n'.join(sorted(lines, key=lambda s: s[34:])) + '\n')
    print('SyRIP v%s written to %s (%d files)' % (VERSION, a.out, len(lines)))


if __name__ == '__main__':
    main()

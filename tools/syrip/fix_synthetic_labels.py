"""Replace the wrong synthetic labels in syrip_for_train.zip with the SyRIP.zip ones.

The train annotation file shipped in syrip_for_train.zip (dated 2021-11-30) has the
right labels for the 200 real images but wrong labels for all 1000 synthetic images
(train10000-train10999): they come from a different render batch, and 46 of them also
have the wrong width/height. The images themselves are byte-identical to SyRIP.zip,
whose 200R_1000S annotation file (dated 2020-11-15) has the correct synthetic labels.

For every synthetic image this script copies the image record and its annotation from
the correct file (matched by file_name, ids must agree) and keeps everything else
(real images, categories, record order) from the input file. It then checks that the
json width/height match the actual image files and that labelled keypoints lie inside
the image. The output is written to a new file; inputs are never modified.

    python tools/syrip/fix_synthetic_labels.py \
        --bad  <syrip_for_train>/annotations/person_keypoints_train_infant.json \
        --good <SyRIP>/annotations/200R_1000S/person_keypoints_train_infant.json \
        --images <SyRIP>/images/train_infant \
        --out  <new_root>/annotations/person_keypoints_train_infant.json
"""
import argparse
import json
import os
import sys

from PIL import Image


def load(path):
    with open(path) as f:
        return json.load(f)


def by_file(d):
    anns = {}
    for a in d['annotations']:
        if a['image_id'] in anns:
            sys.exit('image_id %s has more than one annotation' % a['image_id'])
        anns[a['image_id']] = a
    return {im['file_name']: (im, anns[im['id']]) for im in d['images']}


def check_against_images(d, image_dir, keypoints=True):
    """Return a list of problems: missing files, size mismatches, keypoints outside."""
    anns = {a['image_id']: a for a in d['annotations']}
    problems = []
    for im in d['images']:
        path = os.path.join(image_dir, im['file_name'])
        if not os.path.exists(path):
            problems.append('missing file %s' % im['file_name'])
            continue
        w, h = Image.open(path).size
        if (w, h) != (im['width'], im['height']):
            problems.append('%s: file %dx%d, json %dx%d'
                            % (im['file_name'], w, h, im['width'], im['height']))
        k = anns[im['id']]['keypoints'] if keypoints else []
        for j in range(len(k) // 3):
            x, y, v = k[3 * j:3 * j + 3]
            if v > 0 and not (-1 <= x <= w + 1 and -1 <= y <= h + 1):
                problems.append('%s: keypoint %d (%.0f, %.0f) outside %dx%d'
                                % (im['file_name'], j, x, y, w, h))
                break
    return problems


def fix(bad, good):
    """Return (fixed json, number of replaced synthetic records)."""
    good_idx = by_file(good)
    bad_anns = {a['image_id']: a for a in bad['annotations']}
    images, annotations, replaced = [], [], 0
    for im in bad['images']:
        ann = bad_anns[im['id']]
        if im.get('is_synthetic'):
            if im['file_name'] not in good_idx:
                sys.exit('synthetic image %s missing from --good' % im['file_name'])
            g_im, g_ann = good_idx[im['file_name']]
            if g_im['id'] != im['id'] or not g_im.get('is_synthetic'):
                sys.exit('%s: id/is_synthetic disagree between files' % im['file_name'])
            if (g_im, g_ann) != (im, ann):
                replaced += 1
            im, ann = g_im, g_ann
        images.append(im)
        annotations.append(ann)
    out = dict(bad)
    out['images'], out['annotations'] = images, annotations
    return out, replaced


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--bad', required=True, help='syrip_for_train train annotation json')
    p.add_argument('--good', required=True, help='SyRIP.zip 200R_1000S train annotation json')
    p.add_argument('--images', required=True, help='train_infant image folder')
    p.add_argument('--out', required=True, help='output json (must not exist)')
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit('%s exists; refusing to overwrite' % a.out)

    bad = load(a.bad)
    fixed, replaced = fix(bad, load(a.good))
    n_syn = sum(1 for im in fixed['images'] if im.get('is_synthetic'))
    print('replaced %d of %d synthetic records (%d real kept)'
          % (replaced, n_syn, len(fixed['images']) - n_syn))
    print('input file problems: %d' % len(check_against_images(bad, a.images)))
    problems = check_against_images(fixed, a.images)
    for msg in problems[:20]:
        print('   ', msg)
    if problems:
        sys.exit('output still has %d problems; not written' % len(problems))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(fixed, f)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

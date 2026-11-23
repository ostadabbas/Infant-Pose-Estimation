"""Remove test images that are byte-identical (md5) to training images.

Four Test100 images (test20, test42, test46, test50) are exact copies of labelled
training images (train00073, train00315, train00272, train00340). This script hashes
every image listed in the train annotation file and drops matching images from each
test set given with --test. The training set is left unchanged, so the benchmark
does not reward memorising training images.

It also reports (but does not remove) duplicates inside each test set.

    python tools/syrip/dedup_train_test.py \
        --train-json <root>/annotations/person_keypoints_train_infant.json \
        --train-images <root>/images/train_infant \
        --test test100 <SyRIP>/annotations/validate100/person_keypoints_validate_infant.json <SyRIP>/images/validate_infant \
        --test test500 <SyRIP>/annotations/validate500/person_keypoints_validate_infant.json <SyRIP>/images/validate_infant \
        --out-dir <new_dir>

Writes <out-dir>/<name>.json per test set and <out-dir>/dedup_report.json.
"""
import argparse
import collections
import hashlib
import json
import os
import sys


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def hash_listed(d, image_dir):
    """{file_name: md5} for every image listed in annotation json d."""
    return {im['file_name']: md5_file(os.path.join(image_dir, im['file_name']))
            for im in d['images']}


def drop_images(d, file_names):
    """Copy of annotation json d without the given images and their annotations."""
    file_names = set(file_names)
    keep_ids = {im['id'] for im in d['images'] if im['file_name'] not in file_names}
    out = dict(d)
    out['images'] = [im for im in d['images'] if im['id'] in keep_ids]
    out['annotations'] = [a for a in d['annotations'] if a['image_id'] in keep_ids]
    return out


def dedup(train_hashes, test_json, test_hashes):
    """Return (deduplicated json, removed list, intra-test duplicate groups)."""
    train_by_md5 = collections.defaultdict(list)
    for fn, h in train_hashes.items():
        train_by_md5[h].append(fn)
    removed = [dict(test_file=fn, train_files=sorted(train_by_md5[h]), md5=h)
               for fn, h in sorted(test_hashes.items()) if h in train_by_md5]
    test_by_md5 = collections.defaultdict(list)
    for fn, h in test_hashes.items():
        test_by_md5[h].append(fn)
    intra = sorted(sorted(v) for v in test_by_md5.values() if len(v) > 1)
    return drop_images(test_json, [r['test_file'] for r in removed]), removed, intra


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--train-json', required=True)
    p.add_argument('--train-images', required=True)
    p.add_argument('--test', nargs=3, action='append', required=True,
                   metavar=('NAME', 'JSON', 'IMAGE_DIR'))
    p.add_argument('--out-dir', required=True)
    a = p.parse_args()
    if os.path.exists(a.out_dir):
        sys.exit('%s exists; refusing to overwrite' % a.out_dir)

    with open(a.train_json) as f:
        train_hashes = hash_listed(json.load(f), a.train_images)
    print('hashed %d training images' % len(train_hashes))

    os.makedirs(a.out_dir)
    report = {}
    for name, test_json_path, image_dir in a.test:
        with open(test_json_path) as f:
            test_json = json.load(f)
        clean, removed, intra = dedup(train_hashes, test_json, hash_listed(test_json, image_dir))
        with open(os.path.join(a.out_dir, name + '.json'), 'w') as f:
            json.dump(clean, f)
        report[name] = dict(before=len(test_json['images']), after=len(clean['images']),
                            removed=removed, intra_test_duplicates_kept=intra)
        print('%s: %d -> %d images; removed %s; intra-set duplicates (kept): %s'
              % (name, len(test_json['images']), len(clean['images']),
                 ['%s=%s' % (r['test_file'], '/'.join(r['train_files'])) for r in removed], intra))
    with open(os.path.join(a.out_dir, 'dedup_report.json'), 'w') as f:
        json.dump(report, f, indent=1)


if __name__ == '__main__':
    main()

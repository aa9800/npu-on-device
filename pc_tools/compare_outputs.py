"""Compare detection outputs, not ground-truth accuracy or HEF acceptance."""
import argparse
from pathlib import Path
from common import check_classes, number, read_json, relative_name, write_json, configure_console


def load_records(path, width=None, height=None, box_format='xyxy', normalized=False,
                 threshold=.25):
    document = read_json(path)
    if not isinstance(document, dict):
        raise ValueError('Expected a JSON object')
    if document.get('status', 'complete') != 'complete':
        raise ValueError('Input inference report is not complete')
    records = document.get('records')
    if not isinstance(records, list) or not records:
        raise ValueError('Expected a nonempty records list, including empty-detection images')
    result = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Each record must be a JSON object')
        image = relative_name(record.get('image'))
        if image in result:
            raise ValueError(f'Duplicate image ID: {image}')
        w, h = record.get('width', width), record.get('height', height)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (w, h)):
            raise ValueError(f'{image}: provide positive width/height or CLI dimensions')
        boxes, scores, classes = (record.get(k) for k in ('xyxy', 'confidence', 'class_id'))
        if not all(isinstance(x, list) for x in (boxes, scores, classes)):
            raise ValueError(f'{image}: xyxy/confidence/class_id must be arrays')
        if len(boxes) != len(scores) or len(boxes) != len(classes):
            raise ValueError(f'{image}: inconsistent array lengths')
        detections = []
        for index, (box, score, cid) in enumerate(zip(boxes, scores, classes)):
            if isinstance(cid, bool) or not isinstance(cid, int) or not 0 <= cid < 15:
                raise ValueError(f'{image}: class ID must be integer0..14')
            score = number(score, 'confidence')
            if not 0 <= score <= 1:
                raise ValueError(f'{image}: confidence outside0..1')
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f'{image}: expected4 box coordinates')
            values = [number(x, 'coordinate') for x in box]
            if box_format == 'yxyx':
                values = [values[1], values[0], values[3], values[2]]
            elif box_format == 'cxcywh':
                cx, cy, bw, bh = values
                values = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            if normalized:
                if not all(-1e-6 <= x <= 1 + 1e-6 for x in values):
                    raise ValueError(f'{image}: normalized coordinates outside0..1')
                values = [values[0] * w, values[1] * h, values[2] * w, values[3] * h]
            x1, y1, x2, y2 = values
            if not (0 <= x1 < x2 <= w + 1e-3 and 0 <= y1 < y2 <= h + 1e-3):
                raise ValueError(f'{image}: invalid/out-of-bounds box; check coordinate convention')
            if score >= threshold:
                detections.append({'index': index, 'xyxy': values,
                                   'confidence': score, 'class_id': cid})
        result[image] = {'width': w, 'height': h, 'detections': detections,
                         'source_sha256': record.get('source_sha256')}
    return result


def match(reference, actual, min_iou):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    matched = []
    for cid in range(15):
        r = [d for d in reference if d['class_id'] == cid]
        a = [d for d in actual if d['class_id'] == cid]
        if not r or not a:
            continue
        rb = np.asarray([d['xyxy'] for d in r], dtype=np.float64)
        ab = np.asarray([d['xyxy'] for d in a], dtype=np.float64)
        low = np.maximum(rb[:, None, :2], ab[None, :, :2])
        high = np.minimum(rb[:, None, 2:], ab[None, :, 2:])
        inter = np.prod(np.maximum(high - low, 0), axis=2)
        ra = np.prod(rb[:, 2:] - rb[:, :2], axis=1)
        aa = np.prod(ab[:, 2:] - ab[:, :2], axis=1)
        iou = inter / (ra[:, None] + aa[None, :] - inter)
        valid = iou >= min_iou
        # One valid match outweighs every possible IoU tie-break combined.
        weights = np.where(valid, max(len(r), len(a)) + 1 + iou, 0)
        ri, ai = linear_sum_assignment(weights, maximize=True)
        for x, y in zip(ri, ai):
            if valid[x, y]:
                matched.append({'reference_index': r[x]['index'],
                                'actual_index': a[y]['index'], 'class_id': cid,
                                'iou': float(iou[x, y]),
                                'confidence_abs_difference': abs(
                                    r[x]['confidence'] - a[y]['confidence']),
                                'coordinate_max_abs_difference_pixels': float(
                                    np.max(np.abs(rb[x] - ab[y])))})
    return matched


def compare(reference, actual, min_iou):
    if set(reference) != set(actual):
        missing = sorted(set(reference) - set(actual))
        extra = sorted(set(actual) - set(reference))
        raise ValueError(f'Image ID sets differ; missing={missing[:10]}, extra={extra[:10]}')
    images = []
    for image in sorted(reference):
        r, a = reference[image], actual[image]
        if (r['width'], r['height']) != (a['width'], a['height']):
            raise ValueError(f'{image}: image dimensions differ')
        if r['source_sha256'] and a['source_sha256'] and r['source_sha256'] != a['source_sha256']:
            raise ValueError(f'{image}: source pixel file hashes differ')
        matches = match(r['detections'], a['detections'], min_iou)
        used_r = {m['reference_index'] for m in matches}
        used_a = {m['actual_index'] for m in matches}
        images.append({'image': image, 'reference_count': len(r['detections']),
                       'actual_count': len(a['detections']), 'matched_count': len(matches),
                       'matches': matches,
                       'unmatched_reference_indices': [d['index'] for d in r['detections'] if d['index'] not in used_r],
                       'unmatched_actual_indices': [d['index'] for d in a['detections'] if d['index'] not in used_a]})
    matches = [m for image in images for m in image['matches']]
    rtotal = sum(i['reference_count'] for i in images)
    atotal = sum(i['actual_count'] for i in images)
    return {'purpose': 'Output agreement diagnostics; not mAP, safety, or HEF acceptance',
            'images': len(images), 'reference_detections': rtotal,
            'actual_detections': atotal, 'matched': len(matches),
            'unmatched_reference': rtotal - len(matches),
            'unmatched_actual': atotal - len(matches),
            'all_detections_matched': rtotal == atotal == len(matches),
            'min_matched_iou': min((m['iou'] for m in matches), default=None),
            'max_matched_confidence_abs_difference': max(
                (m['confidence_abs_difference'] for m in matches), default=None),
            'per_image': images}


def main():
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--actual', type=Path, required=True)
    parser.add_argument('--classes', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--image-width', type=int)
    parser.add_argument('--image-height', type=int)
    parser.add_argument('--actual-box-format', choices=['xyxy', 'yxyx', 'cxcywh'], default='xyxy')
    parser.add_argument('--actual-normalized', action='store_true')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--match-iou', type=float, default=.95)
    parser.add_argument('--require-all', action='store_true',
                        help='Exit3 on unmatched detections; optional float-regression check')
    args = parser.parse_args()
    try:
        if not 0 <= args.confidence <= 1 or not 0 < args.match_iou <= 1:
            raise ValueError('Invalid confidence or match-iou')
        if args.report.exists():
            raise ValueError('Report exists; choose a new filename')
        check_classes(args.classes)
        reference = load_records(args.reference, args.image_width, args.image_height,
                                 threshold=args.confidence)
        actual = load_records(args.actual, args.image_width, args.image_height,
                              args.actual_box_format, args.actual_normalized, args.confidence)
        result = compare(reference, actual, args.match_iou)
        result['settings'] = {'confidence': args.confidence, 'match_iou': args.match_iou,
                              'actual_box_format': args.actual_box_format,
                              'actual_normalized': args.actual_normalized}
        write_json(args.report, result)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'ERROR: {exc}\n')
    print(f'{result["images"]} images: matched {result["matched"]}; '
          f'unmatched reference={result["unmatched_reference"]}, actual={result["unmatched_actual"]}')
    if args.require_all and not result['all_detections_matched']:
        parser.exit(3, 'Output agreement requirement not met\n')


if __name__ == '__main__':
    main()

"""Schema/coordinate/corruption checks using existing real model outputs.

Modified records below are negative unit-test inputs, never hardware results.
"""
from pathlib import Path
import copy
import hashlib
import json
import tempfile
import unittest
import zipfile
from common import check_classes, read_json, default_project_root
from compare_outputs import compare, load_records
from verify_zip import verify

REFERENCE = default_project_root() / 'v3/deliverables/hef_reference'
CLASSES = REFERENCE.parent / 'classes.json'


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REFERENCE.is_dir():
            raise RuntimeError('Real reference inputs missing; extract the model bundle first')
        cls.raw = read_json(REFERENCE / 'expected_onnx.json')
        cls.reference = load_records(REFERENCE / 'expected_pt.json', 640, 640)

    def modified(self, doc, **kwargs):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'negative_or_transformed_unit_input.json'
            path.write_text(json.dumps(doc), encoding='utf-8')
            return load_records(path, 640, 640, **kwargs)

    def test_real_pt_onnx_agreement(self):
        actual = load_records(REFERENCE / 'expected_onnx.json', 640, 640)
        result = compare(self.reference, actual, .95)
        self.assertEqual(result['matched'], 500)
        self.assertTrue(result['all_detections_matched'])

    def test_real_detection_order_does_not_change_matching(self):
        document = copy.deepcopy(self.raw)
        document['records'].reverse()
        for row in document['records']:
            for key in ['xyxy', 'confidence', 'class_id']:
                row[key].reverse()
        result = compare(self.reference, self.modified(document), .95)
        self.assertEqual(result['matched'], 500)

    def test_normalized_yxyx_roundtrip_on_real_boxes(self):
        document = copy.deepcopy(self.raw)
        for row in document['records']:
            row['xyxy'] = [[y1 / 640, x1 / 640, y2 / 640, x2 / 640]
                           for x1, y1, x2, y2 in row['xyxy']]
        actual = self.modified(document, normalized=True, box_format='yxyx')
        self.assertEqual(compare(self.reference, actual, .95)['matched'], 500)

    def test_missing_image_is_not_silent_partial_success(self):
        actual = copy.deepcopy(self.reference)
        actual.pop(next(iter(actual)))
        with self.assertRaisesRegex(ValueError, 'Image ID sets differ'):
            compare(self.reference, actual, .95)

    def test_duplicate_image_rejected(self):
        document = copy.deepcopy(self.raw)
        document['records'].append(document['records'][0])
        with self.assertRaisesRegex(ValueError, 'Duplicate image'):
            self.modified(document)

    def test_unknown_class_id_rejected(self):
        document = copy.deepcopy(self.raw)
        document['records'][0]['class_id'][0] = 15
        with self.assertRaisesRegex(ValueError, 'class ID'):
            self.modified(document)

    def test_nonfinite_coordinate_rejected(self):
        document = copy.deepcopy(self.raw)
        document['records'][0]['xyxy'][0][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            self.modified(document)

    def test_zero_area_box_rejected(self):
        document = copy.deepcopy(self.raw)
        box = document['records'][0]['xyxy'][0]
        box[2] = box[0]
        with self.assertRaisesRegex(ValueError, 'invalid/out-of-bounds'):
            self.modified(document)

    def test_missing_dimensions_not_assumed(self):
        with self.assertRaisesRegex(ValueError, 'width/height'):
            load_records(REFERENCE / 'expected_onnx.json')

    def test_image_dimension_mismatch_rejected(self):
        actual = copy.deepcopy(self.reference)
        actual[next(iter(actual))]['width'] = 1280
        with self.assertRaisesRegex(ValueError, 'dimensions differ'):
            compare(self.reference, actual, .95)

    def test_bad_class_map_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'classes.json'
            names = read_json(CLASSES)
            names['0'] = 'wrong class'
            path.write_text(json.dumps(names))
            with self.assertRaises(ValueError):
                check_classes(path)

    def test_onnx_batch_mismatch_rejected(self):
        import onnx
        from inspect_model import inspect
        with tempfile.TemporaryDirectory() as temp:
            graph = onnx.load(str(REFERENCE.parent / 'best.onnx'))
            graph.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
            path = Path(temp) / 'wrong_batch_unit_fixture.onnx'
            onnx.save(graph, str(path))
            with self.assertRaisesRegex(ValueError, 'static shapes'):
                inspect(path, CLASSES)

    def test_onnx_label_order_mismatch_rejected(self):
        import onnx
        from inspect_model import inspect
        with tempfile.TemporaryDirectory() as temp:
            graph = onnx.load(str(REFERENCE.parent / 'best.onnx'))
            prop = next(p for p in graph.metadata_props if p.key == 'names')
            prop.value = prop.value.replace('apple', 'wrong class')
            path = Path(temp) / 'wrong_label_unit_fixture.onnx'
            onnx.save(graph, str(path))
            with self.assertRaisesRegex(ValueError, 'names metadata'):
                inspect(path, CLASSES)

    def test_zip_member_checksum_corruption_rejected(self):
        real_bytes = CLASSES.read_bytes()
        manifest = {'classes.json': {'bytes': len(real_bytes),
                    'sha256': hashlib.sha256(real_bytes).hexdigest()}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'corrupted_unit_fixture.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('classes.json', b'X' + real_bytes[1:])
                archive.writestr('SHA256SUMS.json', json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                verify(path)

    def test_zip_traversal_name_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'unsafe_unit_fixture.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('../classes.json', CLASSES.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Unsafe relative name'):
                verify(path)


if __name__ == '__main__':
    unittest.main(verbosity=2)

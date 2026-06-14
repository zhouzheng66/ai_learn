import ast
import unittest
from pathlib import Path


SOURCE = Path(__file__).with_name("AlexNet.py")


class StandaloneAlexNetTest(unittest.TestCase):
    def test_module_has_no_package_relative_imports(self):
        tree = ast.parse(SOURCE.read_text())
        relative_imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.level > 0
        ]
        self.assertEqual(relative_imports, [])

    def test_module_exposes_model_factory_and_weight_loader(self):
        tree = ast.parse(SOURCE.read_text())
        names = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        }
        self.assertTrue({"AlexNet", "alexnet", "load_pretrained_weights"} <= names)


if __name__ == "__main__":
    unittest.main()
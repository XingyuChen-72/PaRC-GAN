"""Audit the allowlisted release for accidental disclosures and binary assets."""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {
    '.gitignore', 'README.md', 'requirements.txt', 'requirements-images.txt',
    'demo_evaluation.py', 'evaluate_statistics.py', 'audit_release.py', 'MANIFEST.json',
    'configs/demo.json', 'docs/EVALUATION.md', 'docs/RELEASE_SCOPE.md',
    'data/README.md', 'results/README.md', 'interfaces/__init__.py',
    'interfaces/generator.py', 'parcgan/__init__.py', 'parcgan/metrics.py',
    'parcgan/symptom_reference.py', 'parcgan/ltcs.py', 'parcgan/image_measurements.py',
    'parcgan/statistics.py', 'parcgan/quality.py', 'parcgan/classification.py',
    'tests/test_evaluation.py',
}


def audit():
    issues = []
    shipped = set()
    for path in ROOT.rglob('*'):
        if not path.is_file():
            continue
        name = path.relative_to(ROOT).as_posix()
        if any(part in {'.git', '.venv', '__pycache__'} for part in path.relative_to(ROOT).parts):
            continue
        if name.startswith('results/') and name != 'results/README.md':
            continue  # Locally created outputs are ignored by Git.
        shipped.add(name)
        if name not in FILES:
            issues.append(f'Unlisted file: {name}')
            continue
        text = path.read_text(encoding='utf-8')
        patterns = {
            'drive path': r'(?i)(?<![a-z])[a-z]:[\\/]',
            'server/home path': r'(?<![\w.])/(?:home|Users|mnt|srv|scratch|root|data|tmp|workspace)/',
            'UNC path': r'\\\\[A-Za-z0-9_.-]+\\',
            'Chinese draft text': r'[\u3400-\u4dbf\u4e00-\u9fff]',
            'private key': r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
            'credential assignment': r'(?i)(?:api_key|access_token|password)\s*=\s*[\x22\x27][^\x22\x27]+',
            'email': r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}',
        }
        for label, pattern in patterns.items():
            if re.search(pattern, text):
                issues.append(f'{label}: {name}')
        if path.suffix == '.py':
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or '']
                    if any(m.split('.')[0] in {'torch', 'torchvision', 'model', 'models', 'train'} for m in modules):
                        issues.append(f'Core model dependency: {name}')
            if name == 'interfaces/generator.py':
                methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
                if len(methods) != 1 or methods[0].name != 'forward' or len(methods[0].body) != 1 or not isinstance(methods[0].body[0], ast.Raise):
                    issues.append('Generator placeholder contains computation')
    for name in FILES - shipped:
        issues.append(f'Missing release file: {name}')
    manifest_path = ROOT / 'MANIFEST.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if set(manifest['sha256']) != FILES - {'MANIFEST.json'}:
            issues.append('Manifest does not cover the complete release')
        for name, expected in manifest['sha256'].items():
            path = ROOT / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                issues.append(f'Manifest mismatch: {name}')
    return issues


if __name__ == '__main__':
    findings = audit()
    print(json.dumps({'status': 'PASS' if not findings else 'FAIL', 'issues': findings}, indent=2))
    raise SystemExit(bool(findings))

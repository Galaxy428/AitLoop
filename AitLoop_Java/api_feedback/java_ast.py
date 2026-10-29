"""JavaParser-backed source/call parsing; never used as a compilation gate."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

class JavaAst:
    def __init__(self, java_home, jar, helper_source=None, cache_dir=None):
        self.java_home, self.jar = Path(java_home), Path(jar)
        source = Path(helper_source) if helper_source else Path(__file__).with_name('FeedbackAst.java')
        fingerprint = hashlib.sha256(source.read_bytes() + self.jar.read_bytes()).hexdigest()[:16]
        cache_root = Path(cache_dir) if cache_dir else Path(__file__).with_name('.parser_cache')
        self.classes = cache_root / fingerprint
        self.classes.mkdir(parents=True, exist_ok=True)
        import fcntl
        with (self.classes / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (self.classes / 'FeedbackAst.class').exists():
                done = subprocess.run([str(self.java_home / 'bin/javac'), '-cp', str(self.jar),
                                       '-d', str(self.classes), str(source)], capture_output=True, text=True, timeout=60)
                if done.returncode:
                    raise RuntimeError('JavaParser bridge build failed: ' + done.stderr)

    def parse_many(self, sources, mode='snippet'):
        if not sources:
            return []
        with tempfile.TemporaryDirectory(prefix='java-feedback-ast-') as temp:
            paths = []
            for index, source in enumerate(sources):
                path = Path(temp) / f'{index}.java'
                path.write_text(source, encoding='utf-8'); paths.append(str(path))
            done = subprocess.run([str(self.java_home / 'bin/java'), '-cp', f'{self.classes}:{self.jar}',
                                   'FeedbackAst', mode, *paths], capture_output=True, text=True, timeout=90)
            if done.returncode:
                raise RuntimeError('JavaParser bridge failed: ' + done.stderr)
        results = []
        for unit in ET.fromstring(done.stdout).findall('unit'):
            result = {'parse_error': unit.findtext('parse_error', ''), 'methods': [], 'calls': [],
                      'module': unit.findtext('package', ''), 'imports': [n.text or '' for n in unit.findall('import')],
                      'raises': [n.text or '' for n in unit.findall('throws')],
                      'return_shape': '+'.join(sorted({n.text or '' for n in unit.findall('return')})) or 'void'}
            for m in unit.findall('method'):
                result['methods'].append({**m.attrib, 'start': int(m.get('start')), 'end': int(m.get('end')),
                                          'column': int(m.get('column')), 'end_column': int(m.get('end_column')), 'signature': m.findtext('signature', ''),
                                          'parameters': [dict(n.attrib) for n in m.findall('parameter')],
                                          'decorators': [n.text or '' for n in m.findall('annotation')]})
            for c in unit.findall('call'):
                result['calls'].append({**c.attrib, 'line': int(c.get('line')),
                                        'expression': c.findtext('expression', ''), 'arguments': [n.text or '' for n in c.findall('arg')]})
            results.append(result)
        return results

    def parse(self, source, mode='snippet'):
        return self.parse_many([source], mode)[0]

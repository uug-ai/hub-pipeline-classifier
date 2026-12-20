import importlib.util
import pathlib
import unittest

_path = pathlib.Path(__file__).resolve().parents[1] / 'utils' / 'kerberos_vault.py'
_spec = importlib.util.spec_from_file_location('kerberos_vault_under_test', _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
KerberosVault = _module.KerberosVault


class SignedUrlScopeTest(unittest.TestCase):
    def headers(self, **kwargs):
        vault = KerberosVault('http://vault/api', 'ak', 'sk', **kwargs)
        return vault.create_headers('a/file.mp4', 'unas')

    def test_default_is_external(self):
        self.assertNotIn('X-Kerberos-Storage-Url-Scope', self.headers())

    def test_internal_sends_scope_header(self):
        headers = self.headers(signed_urls=' Internal ')
        self.assertEqual(headers['X-Kerberos-Storage-Url-Scope'], 'internal')

    def test_external_sends_no_header(self):
        self.assertNotIn('X-Kerberos-Storage-Url-Scope', self.headers(signed_urls='external'))


if __name__ == '__main__':
    unittest.main()

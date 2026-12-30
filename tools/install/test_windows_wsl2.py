import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PS1 = ROOT / "tools/install/install-windows-wsl2.ps1"
GUIDE = ROOT / "docs/windows-wsl2-guide.md"


class WindowsWSL2Tests(unittest.TestCase):
    def test_powershell_installer_structure_and_guards(self):
        src = PS1.read_text(encoding="utf-8")
        # Balanced braces and parentheses (basic structural sanity check).
        self.assertEqual(src.count("{"), src.count("}"))
        self.assertEqual(src.count("("), src.count(")"))
        self.assertIn("https://publicompute.com/install.sh", src)
        self.assertIn("systemd=true", src)
        self.assertIn("nvidia-smi", src)
        self.assertIn("publicompute.cmd", src)
        self.assertIn("[switch]$DryRun", src)
        self.assertIn("[switch]$ConfigureWslMemory", src)
        self.assertIn(".wslconfig", src)
        self.assertIn("memory=", src)
        self.assertIn("12", src)
        self.assertIn("24", src)
        self.assertIn("Win32_ComputerSystem", src)
        self.assertIn("wsl.exe --version", src)
        self.assertIn("zstd", src)
        self.assertIn("Invalid Distro name", src)
        self.assertIn("InstallUrl must be a valid https:// URL", src)

    def test_windows_guide_covers_prerequisites_and_serve(self):
        if not GUIDE.exists():
            self.skipTest("optional guide file not present")
        doc = GUIDE.read_text(encoding="utf-8")
        self.assertIn("WSL2", doc)
        self.assertIn("127.0.0.1:8421", doc)
        self.assertIn("127.0.0.1:8421/ui", doc)
        self.assertIn("publicompute serve", doc)
        self.assertIn("install-windows-wsl2.ps1", doc)
        self.assertIn(".wslconfig", doc)
        self.assertIn("ConfigureWslMemory", doc)
        self.assertIn("memory=12GB", doc)
        self.assertIn("memory=24GB", doc)
        self.assertNotIn("publicompute login", doc)
        self.assertIn("never install a separate Linux NVIDIA driver inside WSL2", doc)


if __name__ == "__main__":
    unittest.main()

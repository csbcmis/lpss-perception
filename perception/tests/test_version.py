"""程式碼指紋。

指紋要回答的是「線上跑的是不是我手上這份」。要能回答，本機（Windows、
工作區 CRLF、有 tools/ 與 tests/）算出來的值必須等於容器裡（Linux、LF、
沒有 tools/ 與 tests/）算出來的值。這兩件事都踩過，症狀都是**指紋永遠對不上**，
而那會被誤讀成「部署沒生效」—— 比沒有指紋更糟，因為它會誤導。
"""

import os

from version import EXCLUDED_DIRS, describe


def write(path, text, newline="\n"):
    """把文字寫成指定換行符的檔案。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline=newline) as handle:
        handle.write(text)


SOURCE = "def f():\n    return 1\n"


class TestFingerprintIsPortable:
    """同一份程式碼在不同平台必須算出同一個指紋。"""

    def test_crlf_and_lf_give_same_fingerprint(self, tmp_path):
        """**換行符不影響程式行為，就不該影響指紋。**

        開發機是 Windows（git core.autocrlf 讓工作區變 CRLF），
        容器是 Linux（LF）。不正規化的話同一份程式碼在兩邊必然不同。
        """
        lf, crlf = tmp_path / "lf", tmp_path / "crlf"
        write(str(lf / "main.py"), SOURCE, newline="\n")
        write(str(crlf / "main.py"), SOURCE, newline="\r\n")
        assert describe(str(lf))[0] == describe(str(crlf))[0]

    def test_excluded_dirs_do_not_change_fingerprint(self, tmp_path):
        """`.dockerignore` 擋掉的目錄不可算進指紋。

        映像裡沒有的東西若算進去，本機的值就永遠不可能跟容器裡的相符。
        """
        root = tmp_path / "src"
        write(str(root / "main.py"), SOURCE)
        before = describe(str(root))[0]
        for name in EXCLUDED_DIRS:
            write(str(root / name / "extra.py"), "x = 1\n")
        assert describe(str(root))[0] == before

    def test_excluded_dirs_cover_dockerignore(self):
        """**這份清單與 `.dockerignore` 必須一致，改一邊就要改另一邊。**

        兩者漂開的症狀是指紋永遠對不上，而且不會有任何錯誤訊息。
        """
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        path = os.path.join(repo, ".dockerignore")
        if not os.path.isfile(path):
            return          # 測試不綁定 repo 佈局，缺檔就跳過
        with open(path, encoding="utf-8") as handle:
            ignored = handle.read()
        for name in ("tests", "tools", "train"):
            if f"perception/{name}" in ignored:
                assert name in EXCLUDED_DIRS, (
                    f".dockerignore 擋掉了 perception/{name}，"
                    f"EXCLUDED_DIRS 也必須排除它")

    def test_content_change_moves_fingerprint(self, tmp_path):
        """內容改了指紋就要變 —— 否則局部更新漏傳一支看不出來。"""
        root = tmp_path / "src"
        write(str(root / "main.py"), SOURCE)
        before = describe(str(root))[0]
        write(str(root / "main.py"), SOURCE.replace("1", "2"))
        assert describe(str(root))[0] != before

    def test_rename_moves_fingerprint(self, tmp_path):
        """檔名也餵進雜湊：搬移或改名一樣要讓指紋變動。"""
        root = tmp_path / "src"
        write(str(root / "main.py"), SOURCE)
        before = describe(str(root))[0]
        os.rename(str(root / "main.py"), str(root / "other.py"))
        assert describe(str(root))[0] != before

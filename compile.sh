"""
C++を再コンパイルする。
C++ファイルを変更した場合に実行する。
"""

cd bullenvs/master/cpplib
python compile.py build_ext --inplace
cd -
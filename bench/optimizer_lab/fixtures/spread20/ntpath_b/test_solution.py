import solution as m


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def _raises(fn):
    try:
        fn()
    except Exception as exc:
        return type(exc).__name__
    return None


def _plain(x):
    import enum
    if isinstance(x, enum.Enum):
        return x.value
    if isinstance(x, tuple):
        return tuple(_plain(y) for y in x)
    if isinstance(x, list):
        return [_plain(y) for y in x]
    return x



def test_ntpath_00():
    eq(_plain(m.join('a', 'b')), 'a\\b', "m.join('a', 'b')")


def test_ntpath_01():
    eq(_plain(m.join('C:\\a', '\\b')), 'C:\\b', "m.join('C:\\\\a', '\\\\b')")


def test_ntpath_02():
    eq(_plain(m.join('C:\\a', 'D:\\b')), 'D:\\b', "m.join('C:\\\\a', 'D:\\\\b')")


def test_ntpath_03():
    eq(_plain(m.join('a\\', 'b')), 'a\\b', "m.join('a\\\\', 'b')")


def test_ntpath_04():
    eq(_plain(m.join('C:', 'a')), 'C:a', "m.join('C:', 'a')")


def test_ntpath_05():
    eq(_plain(m.join('C:\\a', 'C:b')), 'C:\\a\\b', "m.join('C:\\\\a', 'C:b')")


def test_ntpath_06():
    eq(_plain(m.splitdrive('C:\\foo\\bar')), ('C:', '\\foo\\bar'), "m.splitdrive('C:\\\\foo\\\\bar')")


def test_ntpath_07():
    eq(_plain(m.splitdrive('\\\\host\\share\\x')), ('\\\\host\\share', '\\x'), "m.splitdrive('\\\\\\\\host\\\\share\\\\x')")


def test_ntpath_08():
    eq(_plain(m.splitdrive('foo')), ('', 'foo'), "m.splitdrive('foo')")


def test_ntpath_09():
    eq(_plain(m.splitroot('C:\\foo')), ('C:', '\\', 'foo'), "m.splitroot('C:\\\\foo')")


def test_ntpath_10():
    eq(_plain(m.splitroot('\\\\h\\s\\x')), ('\\\\h\\s', '\\', 'x'), "m.splitroot('\\\\\\\\h\\\\s\\\\x')")


def test_ntpath_11():
    eq(_plain(m.splitroot('/foo')), ('', '/', 'foo'), "m.splitroot('/foo')")


def test_ntpath_12():
    eq(_plain(m.splitroot('C:foo')), ('C:', '', 'foo'), "m.splitroot('C:foo')")


def test_ntpath_13():
    eq(_plain(m.split('C:\\a\\b')), ('C:\\a', 'b'), "m.split('C:\\\\a\\\\b')")


def test_ntpath_14():
    eq(_plain(m.split('C:\\a\\')), ('C:\\a', ''), "m.split('C:\\\\a\\\\')")


def test_ntpath_15():
    eq(_plain(m.split('C:a')), ('C:', 'a'), "m.split('C:a')")


def test_ntpath_16():
    eq(_plain(m.splitext('a\\b.txt')), ('a\\b', '.txt'), "m.splitext('a\\\\b.txt')")


def test_ntpath_17():
    eq(_plain(m.splitext('a.b\\c')), ('a.b\\c', ''), "m.splitext('a.b\\\\c')")


def test_ntpath_18():
    eq(_plain(m.splitext('.hidden')), ('.hidden', ''), "m.splitext('.hidden')")


def test_ntpath_19():
    eq(_plain(m.splitext('a.tar.gz')), ('a.tar', '.gz'), "m.splitext('a.tar.gz')")


def test_ntpath_20():
    eq(_plain(m.basename('C:\\a\\b.txt')), 'b.txt', "m.basename('C:\\\\a\\\\b.txt')")


def test_ntpath_21():
    eq(_plain(m.dirname('C:\\a\\b.txt')), 'C:\\a', "m.dirname('C:\\\\a\\\\b.txt')")


def test_ntpath_22():
    eq(_plain(m.isabs('C:\\a')), True, "m.isabs('C:\\\\a')")


def test_ntpath_23():
    eq(_plain(m.isabs('a')), False, "m.isabs('a')")


def test_ntpath_24():
    eq(_plain(m.isabs('\\a')), False, "m.isabs('\\\\a')")


def test_ntpath_25():
    eq(_plain(m.isabs('//host/share/x')), True, "m.isabs('//host/share/x')")


def test_ntpath_26():
    eq(_plain(m.normpath('a/./b/../c')), 'a\\c', "m.normpath('a/./b/../c')")


def test_ntpath_27():
    eq(_plain(m.normpath('C:\\a\\..\\..\\b')), 'C:\\b', "m.normpath('C:\\\\a\\\\..\\\\..\\\\b')")


def test_ntpath_28():
    eq(_plain(m.normpath('')), '.', "m.normpath('')")


def test_ntpath_29():
    eq(_plain(m.normpath('a//b')), 'a\\b', "m.normpath('a//b')")


def test_ntpath_30():
    eq(_plain(m.normpath('C:/a/b/../c')), 'C:\\a\\c', "m.normpath('C:/a/b/../c')")


def test_ntpath_31():
    eq(_plain(m.normpath('..\\..\\a')), '..\\..\\a', "m.normpath('..\\\\..\\\\a')")


def test_ntpath_32():
    eq(_plain(m.normcase('A/B')), 'a\\b', "m.normcase('A/B')")


def test_ntpath_33():
    eq(_plain(m.commonpath(['C:\\a\\b', 'C:\\a\\c'])), 'C:\\a', "m.commonpath(['C:\\\\a\\\\b', 'C:\\\\a\\\\c'])")


def test_ntpath_34():
    eq(_plain(m.commonpath(['C:\\a', 'C:\\a\\b'])), 'C:\\a', "m.commonpath(['C:\\\\a', 'C:\\\\a\\\\b'])")


def test_ntpath_35():
    eq(_plain(m.relpath('C:\\a\\b\\c', 'C:\\a')), 'b\\c', "m.relpath('C:\\\\a\\\\b\\\\c', 'C:\\\\a')")


def test_ntpath_36():
    eq(_plain(m.relpath('C:\\a', 'C:\\a\\b\\c')), '..\\..', "m.relpath('C:\\\\a', 'C:\\\\a\\\\b\\\\c')")


def test_ntpath_37():
    eq(_plain(m.relpath('C:\\a', 'C:\\a')), '.', "m.relpath('C:\\\\a', 'C:\\\\a')")


def test_ntpath_38():
    eq(_plain(_raises(lambda: m.commonpath(['C:\\a', 'D:\\b']))), 'ValueError', "_raises(lambda: m.commonpath(['C:\\\\a', 'D:\\\\b']))")


def test_ntpath_39():
    eq(_plain(_raises(lambda: m.commonpath([]))), 'ValueError', '_raises(lambda: m.commonpath([]))')


def test_ntpath_40():
    eq(_plain(m.isreserved('CON')), True, "m.isreserved('CON')")


def test_ntpath_41():
    eq(_plain(m.isreserved('a.txt')), False, "m.isreserved('a.txt')")


def test_ntpath_42():
    eq(_plain(m.isreserved('NUL.txt')), True, "m.isreserved('NUL.txt')")


def test_ntpath_43():
    eq(_plain(m.isreserved('COM1')), True, "m.isreserved('COM1')")


def test_ntpath_44():
    eq(_plain(m.ismount('\\\\h\\s\\')), True, "m.ismount('\\\\\\\\h\\\\s\\\\')")


def test_ntpath_45():
    eq(_plain(m.ismount('C:\\')), True, "m.ismount('C:\\\\')")


def test_ntpath_46():
    eq(_plain(m.ismount('C:\\a')), False, "m.ismount('C:\\\\a')")

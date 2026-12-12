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



def test_textwrap_00():
    eq(_plain(m.wrap('The quick brown fox jumps over the lazy dog', 15)), ['The quick brown', 'fox jumps over', 'the lazy dog'], "m.wrap('The quick brown fox jumps over the lazy dog', 15)")


def test_textwrap_01():
    eq(_plain(m.fill('hello world foo', 8)), 'hello\nworld\nfoo', "m.fill('hello world foo', 8)")


def test_textwrap_02():
    eq(_plain(m.wrap('word ' * 10, 12, initial_indent='> ', subsequent_indent='  ')), ['> word word', '  word word', '  word word', '  word word', '  word word'], "m.wrap('word ' * 10, 12, initial_indent='> ', subsequent_indent='  ')")


def test_textwrap_03():
    eq(_plain(m.shorten('Hello  world! This is long', 15)), 'Hello [...]', "m.shorten('Hello  world! This is long', 15)")


def test_textwrap_04():
    eq(_plain(m.shorten('Hello world', 5)), '[...]', "m.shorten('Hello world', 5)")


def test_textwrap_05():
    eq(_plain(m.shorten('Hello', 10)), 'Hello', "m.shorten('Hello', 10)")


def test_textwrap_06():
    eq(_plain(m.dedent('   a\n     b\n   c')), 'a\n  b\nc', "m.dedent('   a\\n     b\\n   c')")


def test_textwrap_07():
    eq(_plain(m.dedent('\n  x\n\n  y\n')), '\nx\n\ny\n', "m.dedent('\\n  x\\n\\n  y\\n')")


def test_textwrap_08():
    eq(_plain(m.dedent('\ta\n\tb')), 'a\nb', "m.dedent('\\ta\\n\\tb')")


def test_textwrap_09():
    eq(_plain(m.dedent('  a\n b\n')), ' a\nb\n', "m.dedent('  a\\n b\\n')")


def test_textwrap_10():
    eq(_plain(m.indent('a\nb\n\nc', '> ')), '> a\n> b\n\n> c', "m.indent('a\\nb\\n\\nc', '> ')")


def test_textwrap_11():
    eq(_plain(m.indent('a\n  \nb', '+', lambda l: True)), '+a\n+  \n+b', "m.indent('a\\n  \\nb', '+', lambda l: True)")


def test_textwrap_12():
    eq(_plain(m.wrap('supercalifragilisticexpialidocious word', 10)), ['supercalif', 'ragilistic', 'expialidoc', 'ious word'], "m.wrap('supercalifragilisticexpialidocious word', 10)")


def test_textwrap_13():
    eq(_plain(m.wrap('supercalifragilistic word', 10, break_long_words=False)), ['supercalifragilistic', 'word'], "m.wrap('supercalifragilistic word', 10, break_long_words=False)")


def test_textwrap_14():
    eq(_plain(m.wrap('self-explanatory well-known ideas', 12)), ['self-', 'explanatory', 'well-known', 'ideas'], "m.wrap('self-explanatory well-known ideas', 12)")


def test_textwrap_15():
    eq(_plain(m.wrap('self-explanatory well-known ideas', 12, break_on_hyphens=False)), ['self-explana', 'tory', 'well-known', 'ideas'], "m.wrap('self-explanatory well-known ideas', 12, break_on_hyphens=False)")


def test_textwrap_16():
    eq(_plain(m.wrap('tab\there  and  spaces', 20)), ['tab     here  and', 'spaces'], "m.wrap('tab\\there  and  spaces', 20)")


def test_textwrap_17():
    eq(_plain(m.wrap('a b c d e f g', 5, max_lines=2)), ['a b c', '[...]'], "m.wrap('a b c d e f g', 5, max_lines=2)")


def test_textwrap_18():
    eq(_plain(m.fill('x y z', 3, expand_tabs=False)), 'x y\nz', "m.fill('x y z', 3, expand_tabs=False)")


def test_textwrap_19():
    eq(_plain(m.wrap('foo.  bar. baz', 20, fix_sentence_endings=True)), ['foo.  bar.  baz'], "m.wrap('foo.  bar. baz', 20, fix_sentence_endings=True)")


def test_textwrap_20():
    eq(_plain(m.wrap('  lead', 20, drop_whitespace=False)), ['  lead'], "m.wrap('  lead', 20, drop_whitespace=False)")


def test_textwrap_21():
    eq(_plain(m.wrap('', 10)), [], "m.wrap('', 10)")


def test_textwrap_22():
    eq(_plain(m.wrap('one\ntwo three', 7, replace_whitespace=False)), ['one\ntwo', 'three'], "m.wrap('one\\ntwo three', 7, replace_whitespace=False)")

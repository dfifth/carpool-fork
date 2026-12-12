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



def test_ipaddress_00():
    eq(_plain(str(m.ip_address('192.168.1.1') + 5)), '192.168.1.6', "str(m.ip_address('192.168.1.1') + 5)")


def test_ipaddress_01():
    eq(_plain(int(m.ip_address('10.0.0.1'))), 167772161, "int(m.ip_address('10.0.0.1'))")


def test_ipaddress_02():
    eq(_plain(m.ip_address('2001:db8::1').exploded), '2001:0db8:0000:0000:0000:0000:0000:0001', "m.ip_address('2001:db8::1').exploded")


def test_ipaddress_03():
    eq(_plain(str(m.ip_address('::ffff:1.2.3.4'))), '::ffff:1.2.3.4', "str(m.ip_address('::ffff:1.2.3.4'))")


def test_ipaddress_04():
    eq(_plain(str(m.ip_network('192.168.1.0/24').broadcast_address)), '192.168.1.255', "str(m.ip_network('192.168.1.0/24').broadcast_address)")


def test_ipaddress_05():
    eq(_plain(m.ip_network('192.168.1.0/24').num_addresses), 256, "m.ip_network('192.168.1.0/24').num_addresses")


def test_ipaddress_06():
    eq(_plain(str(m.ip_network('192.168.1.0/24').netmask)), '255.255.255.0', "str(m.ip_network('192.168.1.0/24').netmask)")


def test_ipaddress_07():
    eq(_plain(str(m.ip_network('192.168.1.0/24').hostmask)), '0.0.0.255', "str(m.ip_network('192.168.1.0/24').hostmask)")


def test_ipaddress_08():
    eq(_plain([str(x) for x in m.ip_network('192.168.0.0/30').hosts()]), ['192.168.0.1', '192.168.0.2'], "[str(x) for x in m.ip_network('192.168.0.0/30').hosts()]")


def test_ipaddress_09():
    eq(_plain([str(x) for x in m.ip_network('192.168.0.0/24').subnets(prefixlen_diff=2)]), ['192.168.0.0/26', '192.168.0.64/26', '192.168.0.128/26', '192.168.0.192/26'], "[str(x) for x in m.ip_network('192.168.0.0/24').subnets(prefixlen_diff=2)]")


def test_ipaddress_10():
    eq(_plain(str(m.ip_network('192.168.1.0/24').supernet())), '192.168.0.0/23', "str(m.ip_network('192.168.1.0/24').supernet())")


def test_ipaddress_11():
    eq(_plain([str(x) for x in m.collapse_addresses([m.ip_network('10.0.0.0/25'), m.ip_network('10.0.0.128/25'), m.ip_network('10.0.1.0/24')])]), ['10.0.0.0/23'], "[str(x) for x in m.collapse_addresses([m.ip_network('10.0.0.0/25'), m.ip_network('10.0.0.128/25'), m.ip_network('10.0.1.0/24')])]")


def test_ipaddress_12():
    eq(_plain([str(x) for x in m.summarize_address_range(m.ip_address('192.0.2.0'), m.ip_address('192.0.2.130'))]), ['192.0.2.0/25', '192.0.2.128/31', '192.0.2.130/32'], "[str(x) for x in m.summarize_address_range(m.ip_address('192.0.2.0'), m.ip_address('192.0.2.130'))]")


def test_ipaddress_13():
    eq(_plain([str(x) for x in m.summarize_address_range(m.ip_address('10.0.0.5'), m.ip_address('10.0.0.5'))]), ['10.0.0.5/32'], "[str(x) for x in m.summarize_address_range(m.ip_address('10.0.0.5'), m.ip_address('10.0.0.5'))]")


def test_ipaddress_14():
    eq(_plain([str(x) for x in m.summarize_address_range(m.ip_address('10.0.0.1'), m.ip_address('10.0.1.6'))]), ['10.0.0.1/32', '10.0.0.2/31', '10.0.0.4/30', '10.0.0.8/29', '10.0.0.16/28', '10.0.0.32/27', '10.0.0.64/26', '10.0.0.128/25', '10.0.1.0/30', '10.0.1.4/31', '10.0.1.6/32'], "[str(x) for x in m.summarize_address_range(m.ip_address('10.0.0.1'), m.ip_address('10.0.1.6'))]")


def test_ipaddress_15():
    eq(_plain([str(x) for x in m.summarize_address_range(m.ip_address('2001:db8::1'), m.ip_address('2001:db8::8'))]), ['2001:db8::1/128', '2001:db8::2/127', '2001:db8::4/126', '2001:db8::8/128'], "[str(x) for x in m.summarize_address_range(m.ip_address('2001:db8::1'), m.ip_address('2001:db8::8'))]")


def test_ipaddress_16():
    eq(_plain(_raises(lambda: list(m.summarize_address_range(m.ip_address('10.0.0.9'), m.ip_address('10.0.0.1'))))), 'ValueError', "_raises(lambda: list(m.summarize_address_range(m.ip_address('10.0.0.9'), m.ip_address('10.0.0.1'))))")


def test_ipaddress_17():
    eq(_plain([str(x) for x in m.ip_network('10.0.0.0/24').address_exclude(m.ip_network('10.0.0.64/26'))]), ['10.0.0.128/25', '10.0.0.0/26'], "[str(x) for x in m.ip_network('10.0.0.0/24').address_exclude(m.ip_network('10.0.0.64/26'))]")


def test_ipaddress_18():
    eq(_plain(m.ip_address('10.1.2.3').is_private), True, "m.ip_address('10.1.2.3').is_private")


def test_ipaddress_19():
    eq(_plain(m.ip_address('8.8.8.8').is_global), True, "m.ip_address('8.8.8.8').is_global")


def test_ipaddress_20():
    eq(_plain(m.ip_address('127.0.0.1').is_loopback), True, "m.ip_address('127.0.0.1').is_loopback")


def test_ipaddress_21():
    eq(_plain(m.ip_address('224.0.0.1').is_multicast), True, "m.ip_address('224.0.0.1').is_multicast")


def test_ipaddress_22():
    eq(_plain(m.ip_address('169.254.1.1').is_link_local), True, "m.ip_address('169.254.1.1').is_link_local")


def test_ipaddress_23():
    eq(_plain(str(m.ip_interface('192.168.1.5/24').network)), '192.168.1.0/24', "str(m.ip_interface('192.168.1.5/24').network)")


def test_ipaddress_24():
    eq(_plain(m.ip_interface('192.168.1.5/24').with_netmask), '192.168.1.5/255.255.255.0', "m.ip_interface('192.168.1.5/24').with_netmask")


def test_ipaddress_25():
    eq(_plain(m.ip_network('10.0.0.0/8').overlaps(m.ip_network('10.1.0.0/16'))), True, "m.ip_network('10.0.0.0/8').overlaps(m.ip_network('10.1.0.0/16'))")


def test_ipaddress_26():
    eq(_plain(m.ip_address('192.168.1.1').reverse_pointer), '1.1.168.192.in-addr.arpa', "m.ip_address('192.168.1.1').reverse_pointer")


def test_ipaddress_27():
    eq(_plain(_raises(lambda: m.ip_address('256.1.1.1'))), 'ValueError', "_raises(lambda: m.ip_address('256.1.1.1'))")


def test_ipaddress_28():
    eq(_plain(_raises(lambda: m.ip_network('10.0.0.1/24'))), 'ValueError', "_raises(lambda: m.ip_network('10.0.0.1/24'))")


def test_ipaddress_29():
    eq(_plain(str(m.ip_network('10.0.0.1/24', strict=False))), '10.0.0.0/24', "str(m.ip_network('10.0.0.1/24', strict=False))")


def test_ipaddress_30():
    eq(_plain(str(m.ip_network('2001:db8::/32').broadcast_address)), '2001:db8:ffff:ffff:ffff:ffff:ffff:ffff', "str(m.ip_network('2001:db8::/32').broadcast_address)")


def test_ipaddress_31():
    eq(_plain(str(m.ip_address('2001:0db8:0000:0000:0000:0000:0000:0001'))), '2001:db8::1', "str(m.ip_address('2001:0db8:0000:0000:0000:0000:0000:0001'))")


def test_ipaddress_32():
    eq(_plain(m.ip_network('2001:db8::/126').num_addresses), 4, "m.ip_network('2001:db8::/126').num_addresses")


def test_ipaddress_33():
    eq(_plain([str(x) for x in m.ip_network('2001:db8::/126').hosts()]), ['2001:db8::1', '2001:db8::2', '2001:db8::3'], "[str(x) for x in m.ip_network('2001:db8::/126').hosts()]")


def test_ipaddress_34():
    eq(_plain(m.ip_address('::1').is_loopback), True, "m.ip_address('::1').is_loopback")


def test_ipaddress_35():
    eq(_plain(str(m.ip_address(3232235777))), '192.168.1.1', 'str(m.ip_address(3232235777))')


def test_ipaddress_36():
    eq(_plain(m.ip_address('1.2.3.4').packed), b'\x01\x02\x03\x04', "m.ip_address('1.2.3.4').packed")


def test_ipaddress_37():
    eq(_plain(m.IPv4Network('192.168.0.0/16').prefixlen), 16, "m.IPv4Network('192.168.0.0/16').prefixlen")


def test_ipaddress_38():
    eq(_plain(m.ip_network('10.0.0.0/24') < m.ip_network('10.0.1.0/24')), True, "m.ip_network('10.0.0.0/24') < m.ip_network('10.0.1.0/24')")

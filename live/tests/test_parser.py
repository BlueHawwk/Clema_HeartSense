import unittest

from heartsense_live.sources import parse_line


class ParseLineTest(unittest.TestCase):
    def test_valid_line(self):
        v = parse_line(b"123456,0.1,-9.8,0.2,0,0,0,1,2,3,4,5,6\r\n")
        self.assertEqual(len(v), 13)
        self.assertAlmostEqual(v[2], -9.8)

    def test_messages_and_header(self):
        self.assertEqual(parse_line(b"# chest-2 LOST"), "msg")
        self.assertEqual(parse_line(b"t_us,c1x,c1y,c1z"), "msg")
        self.assertEqual(parse_line(b""), "msg")

    def test_garbled_lines(self):
        self.assertIsNone(parse_line(b"123,0.1,0.2"))                         # too short
        self.assertIsNone(parse_line(b"12x3,0.1,0.2,0.3,0,0,0,0,0,0,0,0,0"))   # not a number
        self.assertIsNone(parse_line(b"1,500,0,0,0,0,0,0,0,0,0,0,0"))          # beyond +-4 g


if __name__ == "__main__":
    unittest.main()

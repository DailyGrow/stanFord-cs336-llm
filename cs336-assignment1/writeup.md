
unicode1:
(a): '\x00' (noted as U+0000)
(b): repr() display it as the escape sequence '\x00', while printing outputs the raw character, which is invisible.
(c): When chr(0) occurs in text, it is represented as '\x00' in the string representation, but it is invisible when printed, although it remains part of the string

unicode2:
(a) utf-8 is the dominant encoding for the Internet, making it easier to process data. And utf-8 uses 1-4 bytes per Unicode character, while utf-16 typically uses 2 or 4 bytes and utf-32 always uses 4 bytes. Also utf-8 is particularly efficient for English text and other ASCII-heavy content so utf-8 is more efficient for storage and reduce vocabulary and training costs.
(b) decode_utf8_bytes_to_str_wrong("好好".encode("utf-8")) produces incorrect output. UTF-8 is a variable-length encoding and a single Chinese character may be represented by multiple bytes, so cannot decode each byte individually into a string while the expression bytes([b]) in the function decodes each byte separately.
(c) \xc0\x00. The byte \xC0 is an invalid UTF-8 leading byte because a 2-byte sequence beginning with 0xC0 encodes a character that could have been represented with a single byte which is an overlong encoding.

import pytest

from arb.services.filename_service import FilenameService


class TestSanitize:
    def test_basic_name(self):
        assert FilenameService.sanitize("M1") == "M1"

    def test_replaces_invalid_chars(self):
        assert FilenameService.sanitize("M<1>") == "M_1_"

    def test_strips_trailing_dots(self):
        assert FilenameService.sanitize("M1.") == "M1"

    def test_strips_trailing_spaces(self):
        assert FilenameService.sanitize("M1 ") == "M1"

    def test_strips_leading_dots(self):
        assert FilenameService.sanitize(".M1") == "M1"

    def test_reserved_name_gets_prefix(self):
        result = FilenameService.sanitize("CON")
        assert result.startswith("_")

    def test_reserved_name_prn(self):
        assert FilenameService.sanitize("PRN").startswith("_")

    def test_reserved_name_nul(self):
        assert FilenameService.sanitize("NUL").startswith("_")

    def test_reserved_name_lpt1(self):
        assert FilenameService.sanitize("LPT1").startswith("_")

    def test_reserved_name_with_extension(self):
        result = FilenameService.sanitize("CON.txt")
        assert result.startswith("_")

    def test_all_invalid_chars_replaced(self):
        result = FilenameService.sanitize("a<b>c:d\"e/f\\g|h?i*j")
        assert result == "a_b_c_d_e_f_g_h_i_j"

    def test_empty_after_strip_falls_back_to_unnamed(self):
        result = FilenameService.sanitize("...")
        assert result == "unnamed"

    def test_invalid_chars_become_underscores(self):
        result = FilenameService.sanitize("<>:\"")
        assert result == "____"

    def test_nfkd_normalization(self):
        result = FilenameService.sanitize("\u00e9tude")
        assert result == "e\u0301tude"

    def test_mixed_case_reserved_still_caught(self):
        assert FilenameService.sanitize("con").startswith("_")
        assert FilenameService.sanitize("Con").startswith("_")

    def test_normal_name_preserved(self):
        assert FilenameService.sanitize("Cortex") == "Cortex"
        assert FilenameService.sanitize("Region_1") == "Region_1"
        assert FilenameService.sanitize("Left-Hemisphere") == "Left-Hemisphere"


class TestValidateSegmentName:
    def test_valid_name(self):
        valid, msg = FilenameService.validate_segment_name("M1")
        assert valid
        assert msg == ""

    def test_empty_name_rejected(self):
        valid, msg = FilenameService.validate_segment_name("")
        assert not valid
        assert "empty" in msg.lower()

    def test_whitespace_only_rejected(self):
        valid, msg = FilenameService.validate_segment_name("   ")
        assert not valid
        assert "empty" in msg.lower()

    def test_name_with_invalid_chars_rejected(self):
        valid, msg = FilenameService.validate_segment_name("M<1>")
        assert not valid
        assert "invalid" in msg.lower()
        assert "M_1_" in msg

    def test_reserved_name_rejected(self):
        valid, msg = FilenameService.validate_segment_name("CON")
        assert not valid


class TestIsReserved:
    def test_con_is_reserved(self):
        assert FilenameService._is_reserved("CON") is True

    def test_prn_is_reserved(self):
        assert FilenameService._is_reserved("PRN") is True

    def test_aux_is_reserved(self):
        assert FilenameService._is_reserved("AUX") is True

    def test_nul_is_reserved(self):
        assert FilenameService._is_reserved("NUL") is True

    def test_com1_is_reserved(self):
        assert FilenameService._is_reserved("COM1") is True

    def test_lpt1_is_reserved(self):
        assert FilenameService._is_reserved("LPT1") is True

    def test_normal_name_not_reserved(self):
        assert FilenameService._is_reserved("M1") is False

    def test_cortex_not_reserved(self):
        assert FilenameService._is_reserved("Cortex") is False

    def test_reserved_with_extension(self):
        assert FilenameService._is_reserved("CON.txt") is True

    def test_case_insensitive(self):
        assert FilenameService._is_reserved("con") is True
        assert FilenameService._is_reserved("Con") is True

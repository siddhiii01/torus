"""Whose answer, which page, which language, which line (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.english import in_english_letters
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild
from torus.validate.lookup import district_named

# These rules complete and correct an address: they rest while ``only_written`` is on.
TEMPLATE = (
    load_config()
    .template("deb_v1")
    .model_copy(
        update={
            "only_written": False,
            "min_model_confidence": 0.0,
            "client_rules": None,  # tested in test_client_rules.py
        }
    )
)
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
Rows = list[dict[str, FieldValue]]
Text = tuple[str, ...]  # section, label, value, then the field a model named

NAME: Text = ("Personal Details", "Name of the Applicant", "SYNTHA MODEL")
HOME: list[Text] = [
    ("Current Residence", "Address 1", "10"),
    ("Current Residence", "Address 2", "SAMPLE LANE"),
    ("Current Residence", "City", "HOWRAH"),
    ("Current Residence", "PIN Code", "711102"),
]


def _rows(*pages: tuple[str, list[Text]], asked: bool = False) -> Rows:
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i) for i in range(len(pages))],
        asked=asked,
        pages=[
            SavedPage(
                index=i,
                page_type=kind,
                texts=[
                    TranscribedText(
                        section=text[0],
                        label=text[1],
                        value=text[2],
                        piece=PIECE,
                        model_confidence=0.95,
                        asked_field=text[3] if len(text) > 3 else None,
                    )
                    for text in texts
                ],
            )
            for i, (kind, texts) in enumerate(pages)
        ],
    )
    result = rebuild(saved, TEMPLATE, config_hash="x", by_rule=True)
    return [dict(row) for row in result.rows]


def _lines(row: dict[str, FieldValue]) -> list[str | None]:
    return [
        row[key].value for key in ("address_line1", "address_line2", "address_line3")
    ]


def test_a_card_of_another_person_fills_no_cell_and_no_row() -> None:
    card: list[Text] = [
        ("", "Name", "OTHERA PERSONEL"),
        ("", "Permanent Account Number", "ABCPD1234E"),
        ("", "Address", "NO.36, OLD COLONY ROAD"),
        ("", "Address 2", "WEST TOWN"),
        ("", "PIN Code", "600045"),
    ]
    rows = _rows(("application_form", [NAME, *HOME]), ("id_card", card))
    assert len(rows) == 1
    assert rows[0]["pan"].value is None
    assert "in the name of OTHERA PERSONEL" in (rows[0]["pan"].reason or "")
    assert rows[0]["source_of_pan_kyc_id"].value is None
    # The same card in the applicant's name counts.
    own = _rows(
        ("application_form", [NAME, *HOME]),
        ("id_card", [("", "Name", "SYNTHA MODEL"), *card[1:]]),
    )
    assert own[0]["pan"].value == "ABCPD1234E" and len(own) == 2


def test_the_answer_under_a_heading_beats_the_same_label_without_one() -> None:
    dates: list[Text] = [
        ("", "Date of Birth", "15081982"),
        ("Personal Details", "Date of Birth", "02031951"),
    ]
    row = _rows(("application_form", [NAME, *dates]))[0]
    assert row["dob"].value == "02031951"
    assert "15081982" in (row["dob"].reason or "")
    assert _rows(("application_form", [NAME, dates[0]]))[0]["dob"].value == "15081982"


def test_an_email_comes_only_from_the_customers_own_pages() -> None:
    bill = ("bank_statement", [("", "E-mail", "help@phone-company.example")])
    form: list[Text] = [NAME, ("", "Preferred e-mail ID", "a.model@example.com")]
    assert _rows(("application_form", [NAME]), bill)[0]["email_id"].value is None
    both = _rows(("application_form", form), bill)[0]["email_id"]
    assert both.value == "a.model@example.com"


@pytest.mark.parametrize(
    ("text", "english"),
    [
        ("২০৩ রোড", "203 Rod"),
        ("राम नगर", "Ram Nagar"),
        ("தேவி காலனி", "Tevi Kalani"),
        ("ಬಳ್ಳಾರಿ", "Ballari"),
        ("Sample 12", "Sample 12"),
    ],
)
def test_indian_scripts_in_english_letters(text: str, english: str) -> None:
    assert in_english_letters(text) == english


def test_english_first_and_by_sound_only_when_there_is_none() -> None:
    local: Text = ("Current Residence", "Address 2", "রাম রোড")
    form = [NAME, HOME[0], local, *HOME[2:]]
    cell = _rows(("application_form", form))[0]["address_line2"]
    assert cell.value == "Ram Rod" and cell.status is FieldStatus.NEEDS_REVIEW
    assert "রাম রোড" in (cell.reason or "")
    both = _rows(("application_form", [NAME, HOME[0], local, *HOME[1:]]))[0]
    assert both["address_line2"].value == "SAMPLE LANE"


def test_a_whole_address_on_the_back_of_a_card_is_split() -> None:
    whole = "12 A, B, Road (31-47) 56 Samplepur Howrah 711102"
    fields = ("address_line1", "address_line2", "address_line3", "address_pincode")
    front: list[Text] = [
        ("ELECTION COMMISSION OF INDIA", "Elector's Name", "SYNTHA MODEL")
    ]
    back: list[Text] = [("Address", "Address", whole, field) for field in fields]
    back += [("Address", "Address", "২০৩ রোড", field) for field in fields]
    rows = _rows(
        ("application_form", [NAME, *HOME]),
        ("id_card", front),
        ("id_card", back),
        asked=True,
    )
    assert _lines(rows[1]) == ["12", "A, B, Road (31-47)", "56 Samplepur"]
    assert rows[1]["address_pincode"].value == "711102"
    assert rows[1]["address_source"].value == "Voter id"  # as on its front


def test_the_district_is_the_city_and_the_town_joins_the_area() -> None:
    form: list[Text] = [
        NAME,
        ("Unit", "Address 1", "21, Sample Street"),
        ("Unit", "City", "SAMPLAPURAM"),
        ("Unit", "District", "TIRUVANNAMALAI"),
        ("Unit", "State", "TAMIL NADU"),
        ("Unit", "PIN Code", "606902"),
    ]
    row = _rows(("application_form", form))[0]
    assert row["address_city"].value == "Tiruvannamalai"
    assert _lines(row) == ["21", "Sample Street", "SAMPLAPURAM"]
    town = _rows(("application_form", [*form[:3], *form[4:]]))[0]
    assert town["address_city"].value == "SAMPLAPURAM"  # no district written


def test_district_names() -> None:
    assert district_named("Thiruvannamalai", None) == "Tiruvannamalai"
    assert district_named("Dist. Truvannamalai", "Tamil Nadu") == "Tiruvannamalai"
    assert district_named("Truvannamalai", None) is None  # misread, state unknown
    assert district_named("Tiruvannamalai", "Kerala") is None
    assert district_named("Sample Nagar", "Kerala") is None


def test_a_landmark_between_the_lines_ends_the_last_line() -> None:
    form = [
        NAME,
        HOME[0],
        ("Current Residence", "Address 2", "SAMPLE LANE, NEAR CLOCK TOWER"),
        ("Current Residence", "Address 3", "OLD TOWN"),
        *HOME[2:],
    ]
    row = _rows(("application_form", form))[0]
    assert _lines(row) == ["10", "SAMPLE LANE", "OLD TOWN, NEAR CLOCK TOWER"]


def test_a_door_number_two_other_places_agree_on() -> None:
    misread = [NAME, ("Current Residence", "Address 1", "16"), *HOME[1:]]
    parent: list[Text] = [
        ("Parent's Residence", "Address 1", "10"),
        ("Parent's Residence", "Address 2", "SAMPLE LANE"),
    ]
    report: list[Text] = [("Visit", "Residence address", "10 SAMPLE LANE")]
    row = _rows(
        ("application_form", [*misread, *parent]), ("verification_report", report)
    )[0]
    assert row["address_line1"].value == "10"
    alone = _rows(("application_form", [*misread, *parent]))[0]
    assert alone["address_line1"].value == "16"  # one other place is not enough


def test_the_sanction_ticket_gives_the_date_and_the_page_of_the_rate() -> None:
    other: list[Text] = [
        ("", "Date of Sanction", "26/09/2013"),
        ("", "Rate of Interest", "12.20%"),
    ]
    ticket: list[Text] = [
        ("Sanction Ticket", "Date of Sanction", "18.10.2019"),
        ("Sanction Ticket", "Rate of Interest", "12.2"),
    ]
    note = ("promissory_note", [("", "Date", "18.10.2013")])
    pages = (("sanction_letter", other), ("sanction_letter", ticket))
    row = _rows(("application_form", [NAME]), *pages, note, note)[0]
    assert row["sanction_ticket"].value == "ST"
    assert row["page_no_of_roi"].value == "3(ST)"
    # Two pages agree on the year; the ticket's last digit was misread.
    assert row["sanction_date"].value == "18.10.2013"
    assert "18.10.2019" in (row["sanction_date"].reason or "")
    assert _rows(*pages, note)[0]["sanction_date"].value == "18.10.2019"


def test_a_first_name_takes_the_initials_of_the_other_column() -> None:
    form: list[Text] = [
        ("Promoter", "First Name", "Syntha", "customer_name"),
        ("Unit", "Name of the Account", "M.S. Syntha", "person_name"),
    ]
    row = _rows(("application_form", form), asked=True)[0]
    assert row["customer_name"].value == "M.S. Syntha"
    assert row["customer_name"].status is FieldStatus.NEEDS_REVIEW


def test_a_pin_code_given_as_its_own_label_is_kept() -> None:
    form = [
        NAME,
        *HOME[:3],
        ("Current Residence", "711102", "711102", "address_pincode"),
    ]
    row = _rows(("application_form", form), asked=True)[0]
    assert row["address_pincode"].value == "711102"


def test_an_address_line_of_a_bill_without_a_label_counts_as_a_place() -> None:
    form: list[Text] = [
        NAME,
        ("Current Residence", "Address 1", "16"),
        *HOME[1:],
        ("Parent's Residence", "Address 1", "10"),
        ("Parent's Residence", "Address 2", "SAMPLE LANE"),
    ]
    bill = ("bank_statement", [("", "", "10 SAMPLE LANE")])
    cell = _rows(("application_form", form), bill)[0]["address_line1"]
    assert cell.value == "10" and cell.status is FieldStatus.NEEDS_REVIEW


def _parents(door: str, street: str, city: str, pin: str) -> list[Text]:
    where = "Parent's Residence"
    return [
        (where, "Address 1", door),
        (where, "Address 2", street),
        (where, "Landmark", "NEAR OLD CLOCK TOWER"),
        (where, "City", city),
        (where, "PIN Code", pin),
    ]


OFFICE: list[Text] = [
    ("Office", "Address 1", "9"),
    ("Office", "Address 2", "MARKET ROAD"),
    ("Office", "Address 3", "WEST TOWN"),
    ("Office", "Landmark", "OPP A.B.C."),
    ("Office", "PIN Code", "711101"),
]


def test_current_parents_and_office_address_each_get_a_row() -> None:
    parents = _parents("54", "HILL VIEW STREET", "MANDYA", "571401")
    form = [NAME, *HOME, ("Current Residence", "Address 3", "SAMPLEPUR"), *parents]
    rows = _rows(("application_form", [*form, *OFFICE]))
    kinds = [row["address_type"].value for row in rows]
    assert kinds == ["H1", "H2", "W"]
    assert _lines(rows[0]) == ["10", "SAMPLE LANE", "SAMPLEPUR"]
    assert _lines(rows[1]) == ["54", "HILL VIEW STREET", "NEAR OLD CLOCK TOWER"]
    assert rows[1]["address_pincode"].value == "571401"
    assert _lines(rows[2]) == ["9", "MARKET ROAD", "WEST TOWN, OPP A.B.C"]


@pytest.mark.parametrize("door", ["10", "16", "SAME AS ABOVE"])
def test_the_same_home_written_twice_is_one_row(door: str) -> None:
    """Also with a misread house number; its landmark counts for both."""
    parents = _parents(door, "SAMPLE LANE", "HOWRAH", "711102")
    if door.startswith("SAME"):
        parents = parents[:1]
    form = [NAME, *HOME, ("Current Residence", "Address 3", "SAMPLEPUR"), *parents]
    rows = _rows(("application_form", form))
    assert len(rows) == 1
    line = rows[0]["address_line3"]
    if door.startswith("SAME"):
        assert line.value == "SAMPLEPUR"
    else:
        assert line.value == "SAMPLEPUR, NEAR OLD CLOCK TOWER"
        assert line.status is FieldStatus.NEEDS_REVIEW


def test_a_landmark_without_a_heading_joins_the_address_before_it() -> None:
    office: list[Text] = [
        text if text[1] != "Landmark" else ("", *text[1:]) for text in OFFICE
    ]
    rows = _rows(("application_form", [NAME, *HOME, *office]))
    assert rows[0]["address_line3"].value is None
    assert rows[1]["address_line3"].value == "WEST TOWN, OPP A.B.C"


UNIT: Text = ("", "Name of the unit", "SAMPLE GARMENTS", "customer_name")
OWNER: Text = ("", "Name(s) of proprietor/partners", "SYNTHA MODEL", "person_name")


def test_the_borrowers_name_comes_before_the_name_of_the_business() -> None:
    row = _rows(("application_form", [UNIT, OWNER, *HOME]), asked=True)[0]
    assert row["customer_name"].value == "SYNTHA MODEL"
    assert row["customer_name"].status is FieldStatus.NEEDS_REVIEW
    assert "SAMPLE GARMENTS" in (row["customer_name"].reason or "")
    # Nobody else was read: the business stays, for a person to check.
    alone = _rows(("application_form", [UNIT, *HOME]), asked=True)[0]
    assert alone["customer_name"].value == "SAMPLE GARMENTS"
    # A name beside the applicant's own label is never replaced.
    named: Text = ("", "Name of the Applicant", "OTHERA PERSONEL", "customer_name")
    kept = _rows(("application_form", [named, OWNER, *HOME]), asked=True)[0]
    assert kept["customer_name"].value == "OTHERA PERSONEL"


def test_the_employers_kind_of_company_is_not_the_customers() -> None:
    where = "Type of Organisation"
    company: Text = (where, where, "Pvt. Ltd. Co", "constitution")
    dob: Text = ("Personal Details", "Date of Birth", "01/01/1974", "dob")
    row = _rows(("application_form", [NAME, company, dob, *HOME]), asked=True)[0]
    assert row["constitution"].value == "Individual"


@pytest.mark.parametrize(("text", "rate"), [("6.1.10", None), ("12.25", "12.25")])
def test_a_rate_has_one_decimal_point(text: str, rate: str | None) -> None:
    note: Text = ("", "interest at the rate of", text, "roi")
    row = _rows(("promissory_note", [NAME, note]), asked=True)[0]
    assert row["roi"].value == rate


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("6TH CROSS, LAKE VIEW", ["12", "6TH CROSS", "LAKE VIEW"]),
        ("6TH CROSS, CALCUTTA", ["12", "6TH CROSS, CALCUTTA", None]),
        ("LAKE VIEW, 6TH CROSS", ["12", "LAKE VIEW, 6TH CROSS", None]),
    ],
)
def test_the_area_behind_the_street_goes_to_the_last_line(
    line: str, expected: list[str | None]
) -> None:
    where = "Current Residence"
    home: list[Text] = [(where, "Address 1", "12"), (where, "Address 2", line)]
    assert _lines(_rows(("application_form", [NAME, *home]))[0]) == expected


def test_a_column_with_fixed_choices_takes_only_one_of_them() -> None:
    unit: Text = ("", "Name of the unit", "SAMPLE GARMENTS", "constitution")
    row = _rows(("application_form", [NAME, unit, *HOME]), asked=True)[0]
    assert row["constitution"].value is None
    kind: Text = ("", "Constitution", "Partnership", "constitution")
    row = _rows(("application_form", [NAME, kind, *HOME]), asked=True)[0]
    assert row["constitution"].value == "Partnership Firm"


def test_a_licence_number_is_never_a_voter_number() -> None:
    old = ("id_card", [("", "Driving Licence Number", "KA-01-1234-06", "dl_no")])
    looks_alike = ("id_card", [("", "Driving Licence Number", "ABC1234567", "dl_no")])
    for card in (old, looks_alike):
        row = _rows(("application_form", [NAME, *HOME]), card, asked=True)[0]
        assert row["voter_id"].value is None
    row = _rows(("application_form", [NAME, *HOME]), old, asked=True)[0]
    assert row["dl_no"].value == "KA-01-1234-06"  # an old format, for a person
    assert row["dl_no"].status is FieldStatus.NEEDS_REVIEW


def test_the_name_of_a_document_is_not_its_number() -> None:
    ticked: Text = ("Verification", "Driving licence", "Driving licence", "dl_no")
    row = _rows(("application_form", [NAME, ticked, *HOME]), asked=True)[0]
    assert row["dl_no"].value is None
    assert row["source_of_dl_kyc_id"].value is None


def _whole(text: str) -> list[Text]:
    keys = ("address_line1", "address_line2", "address_line3")
    return [("", "Address", text, key) for key in keys]


def test_a_home_address_in_one_text_fills_the_lines() -> None:
    whole = _whole("D.No. 12/34-5, Sample Lane, Old Town")
    row = _rows(("application_form", [NAME, *whole]), asked=True)[0]
    assert _lines(row) == ["D.No. 12/34-5", "Sample Lane", "Old Town"]


def test_a_door_number_joins_only_lines_of_the_same_place() -> None:
    form = ("application_form", [NAME, *_whole("D.No. 12/34-5, Sampel Lane. Town")])
    same: Text = ("", "Street", "Sample Lane", "address_line2")
    row = _rows(form, ("promissory_note", [same]), asked=True)[0]
    assert row["address_line1"].value == "D.No. 12/34-5"
    other: Text = ("", "Street", "Hill View Road", "address_line2")
    row = _rows(form, ("promissory_note", [other]), asked=True)[0]
    assert row["address_line1"].value is None


def test_a_household_card_gives_the_source_and_its_district_the_state() -> None:
    head = "HOUSEHOLD CARD"
    card: list[Text] = [
        (head, "Name of Head of Household", "SYNTHA MODEL"),
        (head, "House No", "12/34", "address_line1"),
        (head, "Street", "Sample Lane", "address_line2"),
        (head, "District", "Krishna"),
    ]
    row = _rows(("application_form", card), asked=True)[0]
    assert row["address_source"].value == "Ration card"
    assert row["address_state"].value == "Andhra Pradesh"
    assert "WORKED OUT" in (row["address_state"].reason or "")
    unknown = [*card[:3], (head, "District", "Nowhere")]
    row = _rows(("application_form", unknown), asked=True)[0]
    assert row["address_state"].value is None


def test_a_card_with_the_same_landmark_and_nearly_the_same_house_is_one_home() -> None:
    form: list[Text] = [
        NAME,
        ("Current Residence", "Address 1", "101"),
        ("Current Residence", "Address 2", "SAMPLE LANE"),
        ("Current Residence", "Landmark", "OPP CLOCK TOWER SCHOOL"),
    ]
    card: list[Text] = [
        ("", "Name", "SYNTHA MODEL"),
        ("", "Address", "No 10, Smpl Ln, Opp Clock Tower School"),
    ]
    assert len(_rows(("application_form", form), ("id_card", card))) == 1

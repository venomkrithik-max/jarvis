"""Never store IDs, card/bank numbers or passwords: what each rule catches and lets through."""

import pytest

from jarvis.sensitive import find_sensitive


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("my USN is 1VV21AI001", "USN"),
        ("usn 4sf20cs123 for the form", "USN"),
        ("card 4111 1111 1111 1111 expires 09/28", "card number"),
        ("4111-1111-1111-1111", "card number"),
        ("aadhaar 2345 6789 0123", "Aadhaar"),
        ("my bank account number is 123456789012", "bank account"),
        ("SBI a/c 30212345678", "bank account"),
        ("ifsc SBIN0001234", "IFSC"),
        ("PAN ABCDE1234F", "PAN"),
        ("my wifi password is hunter2", "password"),
        ("login is krithik / pwd: s3cret!", "password"),
        ("UPI PIN is 4321", "PIN/OTP/CVV"),
        ("otp: 834221", "PIN/OTP/CVV"),
        ("cvv 123", "PIN/OTP/CVV"),
        ("gemini key AIzaSyA1234567890abcdefghijklmnopqrstu", "API key or token"),
        ("api key = abcd1234efgh5678", "API key or token"),
        ("reference 9876543210123", "long ID or account number"),
    ],
)
def test_catches(text, reason):
    assert reason in " ".join(find_sensitive(text))


@pytest.mark.parametrize(
    "text",
    [
        "call home at 9876543210",  # a 10-digit phone number is fine
        "exam fee due on 2026-11-20",
        "lab exam in room 204, block B",
        "remind me to change my password",  # mentions a password, contains none
        "buy a PIN-code wise map of Bengaluru",
        "my CGPA is 7.5 and income is 200000",
        "the circular number is VTU/2026/123",
        "pay Rs 1,25,000 tuition",
    ],
)
def test_allows(text):
    assert find_sensitive(text) == []

"""Generate sample_docs/it_security_policy.pdf, a two-page text PDF.

Run with: uv run python scripts/make_sample_pdf.py

fpdf2 is a development dependency used only here. The generated PDF is committed,
so DocProof itself never needs fpdf2. Text is plain ASCII because fpdf2's built-in
fonts only support Latin-1.
"""

from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

OUTPUT = Path(__file__).resolve().parent.parent / "sample_docs" / "it_security_policy.pdf"

# Each inner list is one page: (heading, paragraph) pairs.
PAGES: list[list[tuple[str, str]]] = [
    [
        (
            "Fernhill Labs: IT Security Policy",
            "Fictional sample document for DocProof. Fernhill Labs is a made-up company.",
        ),
        (
            "Passwords",
            "Passwords for company accounts must be at least 14 characters long. Employees "
            "must use the company password manager and must never reuse a company password "
            "on another website. Passwords are changed only when there is a reason to believe "
            "they have been exposed, not on a fixed schedule.",
        ),
        (
            "Multi-factor authentication",
            "Multi-factor authentication is required for email, the code repository, the HR "
            "system and the expense system. Employees use the authenticator app or a hardware "
            "security key. Text message codes are not accepted.",
        ),
        (
            "Reporting incidents",
            "Suspected security incidents, including phishing emails that were clicked, must "
            "be reported to the security team within one hour by writing to the #security "
            "channel or calling the security hotline. Employees are never punished for "
            "reporting their own mistake quickly.",
        ),
        (
            "Updates",
            "Operating system and browser updates must be installed within seven days of "
            "release. Devices that are more than 14 days behind lose access to company "
            "systems until they are updated.",
        ),
    ],
    [
        (
            "Data classification",
            "Company data has three levels: public, internal and confidential. Confidential "
            "data includes customer data, salaries and unreleased product plans. Confidential "
            "data may only be stored in approved company systems and must never be copied to "
            "USB drives or personal cloud storage.",
        ),
        (
            "Lost or stolen devices",
            "A lost or stolen laptop or phone must be reported to the IT team within four "
            "hours. The IT team will lock and wipe the device remotely. A police report is "
            "required for stolen devices.",
        ),
        (
            "Software installation",
            "Employees may install software from the company software catalogue without "
            "approval. Any other software must be approved by the security team before it is "
            "installed. Browser extensions count as software.",
        ),
        (
            "AI tools",
            "Only AI tools approved by the security team may be used with internal data. "
            "Confidential data must never be pasted into an AI tool, including approved ones, "
            "unless the tool has been approved for confidential data in writing.",
        ),
        (
            "Visitors",
            "Visitors must sign in at reception, wear a visitor badge and be accompanied by an "
            "employee at all times in the office.",
        ),
    ],
]


def build_pdf() -> FPDF:
    pdf = FPDF()
    # A fixed date keeps the generated file identical between runs.
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    pdf.set_title("Fernhill Labs: IT Security Policy")
    pdf.set_auto_page_break(auto=False)
    for page in PAGES:
        pdf.add_page()
        for heading, paragraph in page:
            pdf.set_font("Helvetica", style="B", size=13)
            pdf.multi_cell(0, 8, heading, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 6, paragraph, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(4)
    return pdf


def main() -> None:
    build_pdf().output(str(OUTPUT))
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()

"""Generate a fake GST restaurant bill (JPG + PDF) in sample_data/ for testing.
All names/GSTIN are made up."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "sample_data"

LINES = [
    ("center", "SPICE GARDEN RESTAURANT"),
    ("center", "12 MG Road, Bengaluru 560001"),
    ("center", "GSTIN: 29ABCDE1234F1Z5"),
    ("center", "TAX INVOICE"),
    ("left", "Bill No: SG/2026/04512        Date: 05/12/2026"),
    ("left", "Table: 7      Cashier: Ravi"),
    ("rule", ""),
    ("left", "Item                 Qty   Rate    Amount"),
    ("rule", ""),
    ("left", "Paneer Tikka          1   320.00   320.00"),
    ("left", "Veg Biryani           2   280.00   560.00"),
    ("left", "Butter Naan           4    60.00   240.00"),
    ("left", "Fresh Lime Soda       2    90.00   180.00"),
    ("rule", ""),
    ("left", "Sub Total                         1300.00"),
    ("left", "CGST @2.5%                          32.50"),
    ("left", "SGST @2.5%                          32.50"),
    ("left", "Round Off                           -0.00"),
    ("rule", ""),
    ("left", "GRAND TOTAL (Rs.)                 1365.00"),
    ("rule", ""),
    ("left", "Paid by: UPI"),
    ("center", "Thank you! Visit again"),
]


def _font(size: int):
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    font = _font(26)
    w, lh = 760, 42
    img = Image.new("RGB", (w, 80 + lh * len(LINES)), "white")
    d = ImageDraw.Draw(img)
    y = 40
    for kind, text in LINES:
        if kind == "rule":
            d.line((40, y + lh // 2, w - 40, y + lh // 2), fill="black", width=2)
        elif kind == "center":
            tw = d.textlength(text, font=font)
            d.text(((w - tw) / 2, y), text, font=font, fill="black")
        else:
            d.text((40, y), text, font=font, fill="black")
        y += lh
    img.save(OUT / "sample_receipt.jpg", quality=92)
    img.save(OUT / "sample_receipt.pdf")
    print("wrote", OUT / "sample_receipt.jpg", "and", OUT / "sample_receipt.pdf")


if __name__ == "__main__":
    main()

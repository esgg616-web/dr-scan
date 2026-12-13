# ภาพตัวอย่าง

ส่วน "ไม่มีภาพ? ลองภาพตัวอย่าง" บนหน้าเว็บจะแสดงเมื่อ `samples.json` มีภาพอย่างน้อย 1 ภาพ ตอนนี้รายการยังว่าง ส่วนนี้จึงยังไม่แสดง

แตะภาพตัวอย่างในโหมดภาพเดียว ระบบจะวิเคราะห์ทันที ในโหมด 2 ตา ภาพจะไปอยู่ในช่องที่ยังว่าง ผลลัพธ์ PDF และหน้า "เกี่ยวกับโมเดล" จะแสดงที่มาของภาพให้อัตโนมัติ

## กติกา

- ใช้เฉพาะภาพที่เผยแพร่ได้ ได้แก่ public domain, CC0, CC BY (ต้องใส่ชื่อเจ้าของ) หรือภาพที่ได้รับอนุญาตเป็นลายลักษณ์อักษรให้เผยแพร่บนเว็บ
- ภาพผู้ป่วยต้องไม่มีข้อมูลระบุตัวตน ทั้งชื่อ, HN, วันที่ที่พิมพ์บนภาพ และข้อมูล EXIF
- ห้ามใช้ภาพจาก APTOS / Kaggle จนกว่าจะตรวจกติกาว่าเผยแพร่ซ้ำได้
- ไฟล์ละไม่เกินประมาณ 500 KB (ย่อด้านยาวเหลือประมาณ 1024 px) ชื่อไฟล์ใช้ได้เฉพาะ a–z, 0–9, `-`, `_`, `.`
- ภาพตัวอย่างใช้สาธิตการทำงานเท่านั้น ไม่ได้ใช้เทรนหรือวัดผลโมเดล ถ้าผลของโมเดลไม่ตรงกับคำบรรยายของภาพ ให้แสดงตามจริง

## รูปแบบ samples.json

```json
{
  "samples": [
    {
      "file": "normal-left.jpg",
      "title": "จอประสาทตาปกติ",
      "source_label": "ไม่พบโรค",
      "eye": "L",
      "credit": "Mikael Häggström",
      "license": "CC0",
      "source": "https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg"
    }
  ]
}
```

| ช่อง | ความหมาย |
| --- | --- |
| `file` | ชื่อไฟล์ในโฟลเดอร์นี้ (ต้องมี) |
| `title` | ชื่อสั้นที่แสดงใต้ภาพ |
| `source_label` | สิ่งที่แหล่งที่มาบอกไว้ เช่น "ไม่พบโรค" หรือ "เบาหวานขึ้นตา หลังรักษาด้วยเลเซอร์" (ไม่ใช่ผลของโมเดล) |
| `eye` | `R` หรือ `L` ถ้ารู้ว่าเป็นตาข้างไหน |
| `credit`, `license`, `source` | เจ้าของภาพ, สิทธิ์การใช้, ลิงก์หน้าที่มา (https) |

## ภาพที่เผยแพร่ได้

Claude ดาวน์โหลดจากเว็บเหล่านี้ไม่ได้ ต้องดาวน์โหลดเอง

| ภาพ | สิทธิ์ | ลิงก์ |
| --- | --- | --- |
| จอประสาทตาปกติ ตาซ้าย (Mikael Häggström, 2012) | CC0 | https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg |
| เบาหวานขึ้นตา หลังยิงเลเซอร์แบบกระจาย (National Eye Institute, NIH) | Public domain | https://commons.wikimedia.org/wiki/File:Fundus_photo_showing_scatter_laser_surgery_for_diabetic_retinopathy_EDA09.JPG |
| เบาหวานขึ้นตา หลังยิงเลเซอร์เฉพาะจุด (National Eye Institute, NIH) | Public domain | https://commons.wikimedia.org/wiki/File:Fundus_photo_showing_focal_laser_surgery_for_diabetic_retinopathy_EDA10.JPG |
| เบาหวานขึ้นตา มีจุดสีเหลืองจากไขมันและเลือดเก่า (CDC / Lucille H. Young, 1965) | Public domain ต้องให้เครดิต CDC และระบุว่ามาจากเว็บ CDC PHIL | https://wwwn.cdc.gov/phil/Details.aspx?pid=20467 |
| เบาหวานขึ้นตา มีวงสารรั่วรอบจุดรับภาพ (CDC / Lucille H. Young, 1965) | Public domain ต้องให้เครดิต CDC และระบุว่ามาจากเว็บ CDC PHIL | https://wwwn.cdc.gov/phil/Details.aspx?pid=20470 |

ภาพของ NEI และ CDC เป็นภาพหลังรักษาหรือภาพเก่า ไม่มีเฉลยระยะ ICDR จึงเขียนใน `source_label` ได้แค่ตามคำบรรยายของแหล่งที่มา

## วิธีเพิ่มภาพ

- ง่ายที่สุด: เปิดลิงก์ในตาราง กด Download → Original file แล้วแนบไฟล์ในแชตกับ Claude พร้อมบอกว่าเป็นภาพไหน Claude จะย่อภาพ เขียน `samples.json` และอัปขึ้น GitHub ให้
- ทำเอง: บน GitHub เข้าโฟลเดอร์ `samples` กด Add file → Upload files แล้วแก้ `samples.json` ตามรูปแบบข้างบน

ก่อนนำไปสาธิตที่ไม่มีอินเทอร์เน็ต ให้เปิดเว็บตอนออนไลน์แล้วรีเฟรชอีกครั้ง เว็บจะเก็บโมเดลและภาพตัวอย่างไว้ใช้ออฟไลน์

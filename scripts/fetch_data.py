#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RAW = Path("data/raw")


@dataclass
class Source:
    key: str
    name: str
    role: str
    license: str
    license_clear: bool
    size_mb: Optional[int]
    target: str                      # каталог у data/raw/
    url: Optional[str] = None        # None -> лише вручну
    urls: List[str] = field(default_factory=list)   # кілька архівів
    page: str = ""
    manual: List[str] = field(default_factory=list)
    expect_dirs: List[str] = field(default_factory=list)
    note: str = ""
    minimal: bool = False


SOURCES: Dict[str, Source] = {}


def _s(src: Source) -> None:
    SOURCES[src.key] = src


_s(Source(
    key="china_drone",
    name="RDD2022 — China_Drone (2 401 UAV-надирне зображення)",
    role="ВІДКЛАДЕНА цільова область (domain shift). Ніколи в навчанні",
    license="CC BY-SA 4.0", license_clear=True,
    size_mb=153, target="rdd2022_china_drone", minimal=True,
    url="https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_China_Drone.zip",
    page="https://github.com/sekilab/RoadDamageDetector",
    expect_dirs=["images", "annotations"],
    note="512x512, DJI M600 Pro, класи D00/D10/D20/D40, VOC XML, "
         "152.8 МБ, ЛИШЕ train (тестових анотацій немає). "
         "URL узятий з README sekilab — шлях містить сегмент "
         "Country_Specific_Data_CRDDC2022 і префікс RDD2022_ у назві файлу. "
         "Без них S3 віддає 403, маскуючи неіснуючий ключ під AccessDenied.",
))

_s(Source(
    key="uavpdd2023",
    name="UAV-PDD2023 (2 440 зображень, висота 30 м)",
    role="опорне джерело точної таксономії + метричного шару",
    license="CC BY 4.0", license_clear=True,
    size_mb=2100, target="uavpdd2023", minimal=True,
    url="https://zenodo.org/records/8429208/files/UAV-PDD2023.zip?download=1",
    page="https://zenodo.org/records/8429208",
    expect_dirs=["JPEGImages", "Annotations"],
    note="2592x1944, VOC XML, 6 класів. ЄДИНЕ джерело із задокументованою "
         "висотою польоту — знайди в статті параметри камери, щоб відновити GSD.",
))

_s(Source(
    key="highrpd",
    name="HighRPD (11 696 аерознімків, YOLO-формат)",
    role="грубий аерознімковий претрейн (етап A)",
    license="НЕ З'ЯСОВАНА (Data in Brief — очікувано CC BY 4.0)",
    license_clear=False,
    size_mb=None, target="highrpd", minimal=True,
    url=None,
    page="https://data.mendeley.com/datasets/sywswj7djj/1",
    manual=[
        "Відкрити https://data.mendeley.com/datasets/sywswj7djj/1",
        "Натиснути Download all (Mendeley потребує браузерної сесії)",
        "Розпакувати так, щоб вийшло data/raw/highrpd/images і .../labels",
        "ОБОВ'ЯЗКОВО: відкрити data.yaml і перевірити ПОРЯДОК класів.",
        "  Якщо він не line,block,pit — виправити class_map у rdc/taxonomy.py,",
        "  інакше весь етап A вчиться на переплутаних мітках.",
        "ОБОВ'ЯЗКОВО: здобути PDF статті Data in Brief і зафіксувати ліцензію.",
    ],
    expect_dirs=["images", "labels"],
))

_s(Source(
    key="rdd2022_ground",
    name="RDD2022 — наземні підмножини (Japan/India/Czech/US/China_MotorBike)",
    role="вихідна область експерименту з перенесення домену",
    license="CC BY-SA 4.0", license_clear=True,
    size_mb=2378, target="rdd2022_ground",
    urls=[
        f"https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_Japan.zip",              # 1022.9 МБ
        f"https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_India.zip",              # 502.3 МБ
        f"https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_Czech.zip",              # 245.2 МБ
        f"https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_United_States.zip",      # 423.8 МБ
        f"https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_China_MotorBike.zip",    # 183.1 МБ
    ],
    page="https://github.com/sekilab/RoadDamageDetector",
    note="Norway НАВМИСНО пропущено: 9.9 ГБ при 3650x2044, у графік не "
         "вміщується. China_MotorBike потрібен як проміжна точка зору у "
         "драбині ракурсів dashcam -> мотоцикл -> дрон.",
))

_s(Source(
    key="juris_drone",
    name="Road Damage Dataset — JURIS DRONE (4 915 зображень, 8 класів)",
    role="додаткові аеродані — ЛИШЕ ПІСЛЯ АУДИТУ РОЗМІТКИ",
    license="CC BY 4.0", license_clear=True,
    size_mb=None, target="juris_drone",
    url=None,
    page="https://universe.roboflow.com/juris-drone/road-damage-dataset-8jvz5-zrjf5",
    manual=[
        "Roboflow -> Download Dataset -> формат YOLOv8 -> завантажити zip",
        "(або: pip install roboflow, потрібен безкоштовний API-ключ)",
        "Розпакувати в data/raw/juris_drone/",
        "ПОТІМ: python scripts/audit_dataset.py juris_drone --n 200",
        "  немає опису, висоти, метаданих; baseline mAP@50 лише 46.1%",
    ],
    expect_dirs=["train"],
))

_s(Source(
    key="syadil",
    name="Road Damage Classification (Drone) — syadil (100 зображень)",
    role="незалежний зріз для оцінювання (інша команда розмітки)",
    license="CC BY 4.0", license_clear=True,
    size_mb=None, target="syadil",
    url=None,
    page="https://universe.roboflow.com/syadil/road-damage-classification-drone",
    manual=["Roboflow -> Download Dataset -> YOLOv8 -> data/raw/syadil/"],
))

_s(Source(
    key="uav_masks_400",
    name="UAV Road Defect Segmentation (400 зображень + бінарні маски)",
    role="єдина аерознімкова маскова розмітка, що існує публічно",
    license="CC BY 4.0", license_clear=True,
    size_mb=28, target="uav_masks_400",
    url="https://zenodo.org/records/17952339/files/dataset_400_clean.zip?download=1",
    page="https://zenodo.org/records/17952339",
    note="Похідний від RDD2022, тож перетинається з China_Drone — "
         "враховувати при сплітах.",
))

_s(Source(
    key="crack_unet",
    name="khanhha/crack_segmentation — код + ваги UNet_VGG16",
    role="готовий сегментатор філаментних тріщин (нуль навчання)",
    license="НЕ ВКАЗАНА ВЗАГАЛІ", license_clear=False,
    size_mb=None, target="../../weights/crack_segmentation",
    url=None,
    page="https://github.com/khanhha/crack_segmentation",
    manual=[
        "git clone https://github.com/khanhha/crack_segmentation weights/crack_segmentation",
        "Ваги unet_vgg16 — Google Drive, посилання в README репозиторію",
        "IoU 0.4687, Dice 0.6033 (проти 0.17 IoU у zero-shot SAM на тріщинах)",
        "ЛІЦЕНЗІЇ НЕМАЄ — написати автору або замінити на "
        "OpenSistemas/YOLOv8-crack-seg (AGPL-3.0)",
    ],
))


def human(mb: Optional[int]) -> str:
    if mb is None:
        return "?"
    return f"{mb/1024:.1f} ГБ" if mb >= 1024 else f"{mb} МБ"


def cmd_list() -> None:
    print("ДЖЕРЕЛА ДАНИХ\n" + "=" * 78)
    for grp, title in (("minimal", "ОБОВ'ЯЗКОВИЙ МІНІМУМ"),
                       ("other", "ДОДАТКОВІ")):
        print(f"\n{title}\n" + "-" * 78)
        for s in SOURCES.values():
            if (grp == "minimal") != s.minimal:
                continue
            auto = ("авто" if (s.url or s.urls) else "ВРУЧНУ")
            if s.urls:
                auto += f", {len(s.urls)} архівів"
            lic = s.license + ("" if s.license_clear else "  [!]")
            print(f"\n  {s.key}   ({auto}, {human(s.size_mb)})")
            print(f"    {s.name}")
            print(f"    роль:     {s.role}")
            print(f"    ліцензія: {lic}")
            print(f"    сторінка: {s.page}")
            here = RAW / s.target
            print(f"    статус:   {'ЗАВАНТАЖЕНО ' + str(here) if here.exists() else 'відсутнє'}")
    print("\n[!] — ліцензія не з'ясована; потрібен прапорець "
          "--accept-unclear-license")


def _probe(url: str, timeout: int = 15) -> Tuple[str, str]:
    """
    Перевірити ОДИН конкретний ресурс.

    Повертає (вердикт, деталі). Вердикти:
      OK        — ресурс доступний (200/206);
      HTTP nnn  — хост ВІДПОВІВ, але з іншим кодом. Це НЕ блокування мережі:
                  TLS-з'єднання відбулося, отже хост досяжний;
      NET       — з'єднання не встановилося: ось це справжнє блокування
                  або мережева проблема.

    Запит робиться діапазонним GET (Range: bytes=0-0), а не HEAD на корінь
    хоста. Це принципово: корінь S3-бакета майже завжди відповідає 403,
    якщо в ньому вимкнено листинг, — навіть коли сам файл публічний.
    Перевіряти корінь замість файлу означає отримувати хибні «блокування».
    """
    req = Request(url, headers={
        "User-Agent": "Mozilla/5.0 (rdc-fetch/1.1)",
        "Range": "bytes=0-0",
    })
    try:
        with urlopen(req, timeout=timeout) as r:
            return "OK", f"{r.status}, {r.headers.get('Content-Type', '?')}"
    except HTTPError as e:
        if e.code in (403, 407):
            return f"HTTP {e.code}", ("хост відповів — з'єднання є; для кореня "
                                      "бакета/сторінки це нормально")
        if e.code == 416:      # Range not satisfiable — ресурс є
            return "OK", "416 на Range, але ресурс існує"
        return f"HTTP {e.code}", str(getattr(e, "reason", ""))[:60]
    except (URLError, OSError) as e:
        return "NET", f"{type(e).__name__}: {str(e)[:70]}"


def cmd_check() -> None:
    """
    Перевірити доступність САМИХ ФАЙЛІВ, а не коренів хостів.

    Попередня версія цієї функції робила HEAD на 'https://{host}/' і через
    це давала хибні «заблоковано політикою егресу» для S3 (корінь бакета
    без листингу -> 403) і для Roboflow (корінь без JS/авторизації -> 403).
    """
    print("Перевірка доступності ресурсів із цієї машини\n")
    print("  Перевіряються конкретні файли/сторінки, а не корені хостів:")
    print("  корінь S3-бакета відповідає 403 навіть коли файл публічний.\n")

    net_fail: List[str] = []
    for s in SOURCES.values():
        target = s.url or (s.urls[0] if s.urls else None) or s.page
        if not target:
            continue
        verdict, detail = _probe(target)
        auto = "авто" if (s.url or s.urls) else "вручну"
        print(f"  {verdict:<9} {s.key:<16} ({auto})")
        print(f"            {target[:96]}")
        if detail:
            print(f"            {detail}")
        if verdict == "NET":
            net_fail.append(s.key)
        print()

    print("Як читати:")
    print("  OK        файл доступний — качай");
    print("  HTTP 403  хост ВІДПОВІВ. З'єднання є, отже мережа не блокує.")
    print("            Для коренів бакетів і сторінок Roboflow це очікувано.")
    print("            Просто спробуй завантаження — воно, найімовірніше,")
    print("            спрацює. Для Roboflow усе одно потрібен браузер.")
    print("  NET       з'єднання не встановилося — ось це реальна проблема.")
    if net_fail:
        print(f"\n  Недосяжні: {', '.join(net_fail)}")
        print("  Качати з іншої мережі і покласти архів у data/raw/.")
    else:
        print("\n  Мережевих блокувань немає. Запускай:")
        print("    python scripts/fetch_data.py --minimal "
              "--accept-unclear-license")


def download(url: str, dest: Path, expected_mb: Optional[int] = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if shutil.which("curl"):
        cmd = ["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "3",
               "-C", "-", "-o", str(tmp), url]
    elif shutil.which("wget"):
        cmd = ["wget", "-c", "-O", str(tmp), url]
    else:
        raise RuntimeError("Немає ні curl, ні wget")
    print(f"  -> {url}")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        if tmp.exists() and tmp.stat().st_size == 0:
            tmp.unlink()
        raise RuntimeError(
            f"Завантаження не вдалося (код {r.returncode}). Якщо це 403 — хост "
            f"заблокований політикою мережі; качай з іншої машини.")
    tmp.rename(dest)
    mb = dest.stat().st_size / 1e6
    print(f"  завантажено {mb:.1f} МБ -> {dest}")
    if expected_mb and mb < expected_mb * 0.5:
        print(f"  ! УВАГА: очікувалось ~{expected_mb} МБ, отримано {mb:.0f} МБ. "
              f"Можливо, це HTML-сторінка помилки, а не архів.")
    return dest


def extract(archive: Path, into: Path) -> None:
    into.mkdir(parents=True, exist_ok=True)
    print(f"  розпаковую {archive.name} -> {into}")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    elif archive.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            t.extractall(into)
    else:
        raise RuntimeError(f"Невідомий формат: {archive.name}")
    # якщо всередині один каталог — підняти його вміст на рівень вище
    kids = [p for p in into.iterdir() if p.name != archive.name]
    if len(kids) == 1 and kids[0].is_dir():
        inner = kids[0]
        for p in list(inner.iterdir()):
            shutil.move(str(p), str(into / p.name))
        inner.rmdir()
        print(f"  піднято вміст {inner.name}/ на рівень вище")


def verify(s: Source) -> bool:
    root = RAW / s.target
    if not root.exists():
        return False
    if s.expect_dirs:
        missing = [d for d in s.expect_dirs if not (root / d).exists()]
        if missing:
            print(f"  ! у {root} немає очікуваних каталогів: {missing}")
            print(f"    наявне: {[p.name for p in root.iterdir()][:10]}")
            return False
    n_img = sum(1 for _ in root.rglob("*.jpg")) + sum(1 for _ in root.rglob("*.png"))
    n_xml = sum(1 for _ in root.rglob("*.xml"))
    n_txt = sum(1 for _ in root.rglob("*.txt"))
    print(f"  {root}: зображень {n_img}, xml {n_xml}, txt {n_txt}")
    return n_img > 0


def fetch(key: str, accept_unclear: bool, keep_archive: bool) -> bool:
    s = SOURCES[key]
    print(f"\n=== {s.key} — {s.name} ===")
    print(f"    ліцензія: {s.license}")

    if not s.license_clear and not accept_unclear:
        print("  ПРОПУЩЕНО: ліцензія не з'ясована.")
        print("  Використай --accept-unclear-license, якщо усвідомлюєш це,")
        print("  і зафіксуй питання ліцензії в docs/DATA.md до подачі роботи.")
        return False

    root = RAW / s.target
    if verify(s):
        print("  вже завантажено — пропускаю")
        return True

    if s.urls:
        ok_all = True
        for u in s.urls:
            name = u.rsplit("/", 1)[-1]
            sub = name.replace(".zip", "").replace("RDD2022_", "")
            archive = RAW / "_archives" / name
            try:
                if not archive.exists():
                    download(u, archive)
                extract(archive, RAW / s.target / sub)
                if not keep_archive:
                    archive.unlink(missing_ok=True)
            except Exception as e:
                print(f"  ПОМИЛКА на {name}: {e}")
                ok_all = False
        okv = verify(s)
        if s.note:
            print(f"  примітка: {s.note}")
        return ok_all and okv

    if s.url is None:
        print("  АВТОМАТИЧНО НЕ ЗАВАНТАЖУЄТЬСЯ. Кроки вручну:")
        for i, step in enumerate(s.manual, 1):
            print(f"    {i}. {step}")
        if s.note:
            print(f"  примітка: {s.note}")
        return False

    archive = RAW / "_archives" / f"{s.key}{'.zip' if s.url.endswith('zip') or 'zip' in s.url else '.bin'}"
    try:
        if not archive.exists():
            download(s.url, archive, s.size_mb)
        extract(archive, root)
    except Exception as e:
        print(f"  ПОМИЛКА: {e}")
        if s.manual:
            print("  Альтернатива вручну:")
            for i, step in enumerate(s.manual, 1):
                print(f"    {i}. {step}")
        else:
            print(f"  Сторінка джерела: {s.page}")
        return False

    ok = verify(s)
    if ok and not keep_archive:
        archive.unlink(missing_ok=True)
        print("  архів видалено (--keep-archives, щоб зберігати)")
    if s.note:
        print(f"  примітка: {s.note}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keys", nargs="*", help="ключі джерел (див. --list)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--minimal", action="store_true",
                    help="обов'язковий мінімум")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--accept-unclear-license", action="store_true")
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()

    if a.list:
        cmd_list()
        return
    if a.check:
        cmd_check()
        return

    keys = list(a.keys)
    if a.minimal:
        keys += [k for k, s in SOURCES.items() if s.minimal]
    if a.all:
        keys += list(SOURCES)
    keys = list(dict.fromkeys(keys))
    if not keys:
        ap.print_help()
        print("\nПідказка: почни з `--list`, потім `--minimal`.")
        return

    bad = [k for k in keys if k not in SOURCES]
    if bad:
        print(f"Невідомі ключі: {bad}\nДоступні: {sorted(SOURCES)}")
        sys.exit(2)

    done, todo = [], []
    for k in keys:
        (done if fetch(k, a.accept_unclear_license, a.keep_archives)
         else todo).append(k)

    print("\n" + "=" * 78)
    print(f"Готово: {', '.join(done) if done else '—'}")
    if todo:
        print(f"Потребує дій вручну: {', '.join(todo)}")
    print("\nДалі:")
    print("  python scripts/selftest.py")
    print("  python scripts/run_pipeline.py prepare-coarse   # HighRPD")
    print("  python scripts/run_pipeline.py prepare-fine     # решта")


if __name__ == "__main__":
    main()

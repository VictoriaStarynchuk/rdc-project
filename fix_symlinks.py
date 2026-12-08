#!/usr/bin/env python3
"""Перенаправити абсолютні символьні посилання після перейменування папки.

Попередній скрипт на sh робив це по одному посиланню, породжуючи два
процеси на кожне з 45 тисяч, — звідси й відчуття, що він завис. Тут усе
виконує один процес.
"""
import os, sys, json, re

NEW = os.getcwd()
OLD = "/Users/vstarynchuk/master thesis/rdc-project-v2"

fixed = skipped = 0
for root, dirs, files in os.walk("data", followlinks=False):
    for name in dirs + files:
        p = os.path.join(root, name)
        if not os.path.islink(p):
            continue
        t = os.readlink(p)
        if t.startswith(OLD):
            new_t = NEW + t[len(OLD):]
            os.remove(p)
            os.symlink(new_t, p)
            fixed += 1
        else:
            skipped += 1

print(f"перенаправлено: {fixed}")
print(f"не потребували змін: {skipped}")

# метадані
for f in ("reports/evaluation.json",):
    if os.path.exists(f):
        s = open(f, encoding="utf-8").read()
        if OLD in s:
            open(f, "w", encoding="utf-8").write(s.replace(OLD, NEW))
            print(f"оновлено {f}")
import glob
for pat in ("data/processed/*/data.yaml", "runs/train/*/args.yaml"):
    for f in glob.glob(pat):
        s = open(f, encoding="utf-8").read()
        if OLD in s:
            open(f, "w", encoding="utf-8").write(s.replace(OLD, NEW))
            print(f"оновлено {f}")

# перевірка
bad = 0
for root, dirs, files in os.walk("data", followlinks=False):
    for name in dirs + files:
        p = os.path.join(root, name)
        if os.path.islink(p) and os.readlink(p).startswith(OLD):
            bad += 1
print(f"лишилося зі старим шляхом: {bad}")

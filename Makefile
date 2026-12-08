.PHONY: help install selftest fixtures clean-fixtures data prepare smoke calibrate criticality reports clean

PY ?= python3
DEVICE ?= auto
IMGSZ ?= 640
EPOCHS ?= 30
SEGMENTS ?= 50
DRAWS ?= 10000

help:
	@echo "Конвейер підсистеми виявлення пошкоджень (rdc)"
	@echo
	@echo "  make install          залежності"
	@echo "  make selftest         самоперевірка (запускати перед кожним прогоном)"
	@echo
	@echo "  make data             показати джерела даних і статус"
	@echo "  make data-minimal     завантажити обов'язковий мінімум"
	@echo "  make fixtures         СИНТЕТИЧНА фікстура (для розробки без даних)"
	@echo "  make clean-fixtures   видалити фікстуру"
	@echo
	@echo "  make prepare          конвертація + нарізка + спліти (coarse + fine)"
	@echo "  make smoke            крихітний прогін навчання — перевірка шляху"
	@echo "  make calibrate W=...  conformal-калібрування на вагах W"
	@echo "  make criticality      наскрізний прогін L1-L4 + звіт критичності"
	@echo "  make reports          метрологія + таксономія + нормативи"
	@echo
	@echo "Змінні: DEVICE=$(DEVICE) IMGSZ=$(IMGSZ) EPOCHS=$(EPOCHS)"
	@echo "  справжній прогін:  make smoke DEVICE=0 IMGSZ=640 EPOCHS=30"

install:
	$(PY) -m pip install -r requirements.txt

selftest:
	$(PY) scripts/selftest.py

data:
	$(PY) scripts/fetch_data.py --list

data-check:
	$(PY) scripts/fetch_data.py --check

data-minimal:
	$(PY) scripts/fetch_data.py --minimal

fixtures:
	$(PY) scripts/make_fixtures.py

fixtures-small:
	$(PY) scripts/make_fixtures.py --small

clean-fixtures:
	$(PY) scripts/make_fixtures.py --clean

prepare:
	$(PY) scripts/run_pipeline.py prepare-coarse
	$(PY) scripts/run_pipeline.py prepare-fine

smoke:
	$(PY) scripts/smoke_train.py --device $(DEVICE) --imgsz $(IMGSZ) --epochs $(EPOCHS)

calibrate:
	@test -n "$(W)" || (echo "Вкажи ваги: make calibrate W=runs/.../best.pt"; exit 1)
	$(PY) scripts/calibrate_conformal.py --weights $(W) --device $(DEVICE) --imgsz $(IMGSZ)

criticality:
	$(PY) scripts/run_criticality.py --n-segments $(SEGMENTS) --draws $(DRAWS)

reports:
	@mkdir -p reports
	$(PY) -m rdc.measure    > reports/metrology.md
	$(PY) -m rdc.normative  > reports/normative.md
	$(PY) -m rdc.taxonomy   > reports/taxonomy.txt
	$(PY) -c "import sys;sys.path.insert(0,'.');from rdc.criticality import criteria_table,compensation_demo;print(criteria_table());print();print(compensation_demo())" > reports/criteria.md
	@echo "reports/: metrology.md normative.md taxonomy.txt criteria.md"

clean:
	rm -rf data/interim data/processed runs __pycache__ rdc/__pycache__
	@echo "проміжні дані, спліти і прогони видалено (data/raw і reports лишились)"

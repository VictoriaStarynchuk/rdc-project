
CREATE EXTENSION IF NOT EXISTS postgis;

-- --------------------------------------------------------------------------
-- Знімки
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS images (
    image_id        TEXT PRIMARY KEY,
    path            TEXT NOT NULL,
    width_px        INTEGER NOT NULL CHECK (width_px > 0),
    height_px       INTEGER NOT NULL CHECK (height_px > 0),
    dataset_key     TEXT NOT NULL,              -- rdc.taxonomy.DATASETS
    camera_model    TEXT,
    focal_mm        DOUBLE PRECISION,
    sensor_width_mm DOUBLE PRECISION,
    altitude_m      DOUBLE PRECISION,
    gsd_mode        TEXT NOT NULL DEFAULT 'unknown'
                    CHECK (gsd_mode IN ('known', 'interval', 'unknown')),
    gsd_m_median    DOUBLE PRECISION,           -- м/піксель
    gsd_m_lo        DOUBLE PRECISION,
    gsd_m_hi        DOUBLE PRECISION,
    captured_at     TIMESTAMPTZ,
    footprint       GEOMETRY(POLYGON, 4326),    -- контур кадру, якщо відомий
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS images_footprint_gix ON images USING GIST (footprint);

-- --------------------------------------------------------------------------
-- Ділянки — одиниця ранжування (~100 м)
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS segments (
    segment_id      TEXT PRIMARY KEY,
    road_index      TEXT NOT NULL,
    km_from         DOUBLE PRECISION NOT NULL,
    km_to           DOUBLE PRECISION NOT NULL,
    category        TEXT NOT NULL
                    CHECK (category IN ('Ia','Ib','II','III','IV','V')),
    length_m        DOUBLE PRECISION NOT NULL CHECK (length_m > 0),
    width_m         DOUBLE PRECISION NOT NULL CHECK (width_m > 0),
    season          TEXT NOT NULL,

    aadt_proxy      DOUBLE PRECISION NOT NULL,
    betweenness     DOUBLE PRECISION NOT NULL CHECK (betweenness BETWEEN 0 AND 1),
    accident_sites  INTEGER NOT NULL DEFAULT 0,
    population_1km  DOUBLE PRECISION,
    detour_penalty  DOUBLE PRECISION NOT NULL CHECK (detour_penalty BETWEEN 0 AND 1),
    is_synthetic    BOOLEAN NOT NULL DEFAULT TRUE,
    geom            GEOMETRY(LINESTRING, 4326),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (km_to > km_from)
);
CREATE INDEX IF NOT EXISTS segments_geom_gix ON segments USING GIST (geom);
CREATE INDEX IF NOT EXISTS segments_road_idx ON segments (road_index, km_from);

-- --------------------------------------------------------------------------
-- Прогони інференсу
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS inference_runs (
    run_id          TEXT PRIMARY KEY,
    model_name      TEXT NOT NULL,
    model_sha       TEXT,
    imgsz           INTEGER NOT NULL,
    conf_threshold  DOUBLE PRECISION NOT NULL,
    iou_threshold   DOUBLE PRECISION NOT NULL,
    tile_px         INTEGER,
    tile_overlap    DOUBLE PRECISION,
    taxonomy        TEXT NOT NULL DEFAULT 'fine5',
    -- 'ground_truth' означає, що дефекти взяті з розмітки, а не з моделі.
    -- Окреме поле, а не коментар: інакше демонстраційні числа неможливо
    -- відрізнити від справжніх після факту.
    source_kind     TEXT NOT NULL DEFAULT 'model'
                    CHECK (source_kind IN ('model', 'ground_truth')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- --------------------------------------------------------------------------
-- Дефекти
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS defects (
    defect_id       TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES inference_runs(run_id) ON DELETE CASCADE,
    image_id        TEXT REFERENCES images(image_id) ON DELETE SET NULL,
    segment_id      TEXT REFERENCES segments(segment_id) ON DELETE SET NULL,
    cls_name        TEXT NOT NULL
                    CHECK (cls_name IN ('LC','TC','AC','PH','RP')),
    confidence      DOUBLE PRECISION,
    -- піксельна геометрія (у координатах цілого кадру, після глобального NMS)
    bbox_x          DOUBLE PRECISION,
    bbox_y          DOUBLE PRECISION,
    bbox_w          DOUBLE PRECISION,
    bbox_h          DOUBLE PRECISION,
    px_area         DOUBLE PRECISION NOT NULL,
    source_tiles    INTEGER,
    -- L1: метрика з інтервалом. Три числа, не одне.
    area_m2         DOUBLE PRECISION NOT NULL,
    area_lo         DOUBLE PRECISION NOT NULL,
    area_hi         DOUBLE PRECISION NOT NULL,
    length_m        DOUBLE PRECISION,
    gsd_m_used      DOUBLE PRECISION,
    used_mask       BOOLEAN NOT NULL DEFAULT FALSE,
    -- L2: нормативна оцінка
    exceeds_limit   BOOLEAN NOT NULL,
    p_exceeds       DOUBLE PRECISION NOT NULL CHECK (p_exceeds BETWEEN 0 AND 1),
    value           DOUBLE PRECISION NOT NULL CHECK (value BETWEEN 0 AND 1),
    severity        TEXT NOT NULL,
    rule            TEXT NOT NULL,              -- пункт нормативу
    geom            GEOMETRY(POLYGON, 4326),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (area_lo <= area_m2 AND area_m2 <= area_hi)
);
CREATE INDEX IF NOT EXISTS defects_segment_idx ON defects (segment_id);
CREATE INDEX IF NOT EXISTS defects_run_idx ON defects (run_id);
CREATE INDEX IF NOT EXISTS defects_geom_gix ON defects USING GIST (geom);

-- --------------------------------------------------------------------------
-- Стан ділянки (L3) — результат конкретного прогону інференсу
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS segment_conditions (
    run_id              TEXT NOT NULL REFERENCES inference_runs(run_id) ON DELETE CASCADE,
    segment_id          TEXT NOT NULL REFERENCES segments(segment_id) ON DELETE CASCADE,
    pavement_area_m2    DOUBLE PRECISION NOT NULL,
    n_defects           INTEGER NOT NULL,
    total_defect_area_m2 DOUBLE PRECISION NOT NULL,
    defectiveness_pct   DOUBLE PRECISION NOT NULL,
    defectiveness_lo    DOUBLE PRECISION NOT NULL,
    defectiveness_hi    DOUBLE PRECISION NOT NULL,
    damage_per_1000_m2  DOUBLE PRECISION NOT NULL,
    defects_per_100m2   DOUBLE PRECISION NOT NULL,
    max_defect_value    DOUBLE PRECISION NOT NULL,
    mean_defect_value   DOUBLE PRECISION NOT NULL,
    exceeds_total_limit BOOLEAN NOT NULL,
    screen_class        TEXT NOT NULL CHECK (screen_class IN ('good','fair','poor')),
    repair_type         TEXT NOT NULL,
    deadline_days       DOUBLE PRECISION NOT NULL,
    urgency             DOUBLE PRECISION NOT NULL CHECK (urgency BETWEEN 0 AND 1),
    rules               TEXT[] NOT NULL DEFAULT '{}',
    PRIMARY KEY (run_id, segment_id)
);

-- --------------------------------------------------------------------------
-- Прогони критичності (L4)
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS criticality_runs (
    crit_run_id     TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES inference_runs(run_id) ON DELETE CASCADE,
    weight_route    TEXT NOT NULL,              -- entropy | CRITIC | BWM | manual
    weights         DOUBLE PRECISION[] NOT NULL,
    criteria_keys   TEXT[] NOT NULL,            -- порядок стовпців, явно
    v_param         DOUBLE PRECISION NOT NULL CHECK (v_param BETWEEN 0 AND 1),
    weight_mode     TEXT NOT NULL CHECK (weight_mode IN ('dirichlet','uniform','fixed')),
    concentration   DOUBLE PRECISION,
    n_draws         INTEGER NOT NULL,
    seed            INTEGER NOT NULL,
    cutpoint_rank   INTEGER,                    -- NULL = чіткого розриву немає
    notes           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS criticality_results (
    crit_run_id     TEXT NOT NULL REFERENCES criticality_runs(crit_run_id) ON DELETE CASCADE,
    segment_id      TEXT NOT NULL REFERENCES segments(segment_id) ON DELETE CASCADE,
    point_rank      INTEGER NOT NULL,
    mean_rank       DOUBLE PRECISION NOT NULL,
    p_top_1         DOUBLE PRECISION,
    p_top_3         DOUBLE PRECISION,
    p_top_5         DOUBLE PRECISION,
    p_top_10        DOUBLE PRECISION,
    confidence      DOUBLE PRECISION NOT NULL,
    central_weights DOUBLE PRECISION[],
    criteria_values DOUBLE PRECISION[] NOT NULL,
    PRIMARY KEY (crit_run_id, segment_id)
);
CREATE INDEX IF NOT EXISTS crit_results_rank_idx
    ON criticality_results (crit_run_id, point_rank);

-- --------------------------------------------------------------------------
-- Зручний перегляд останнього рейтингу
-- --------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_latest_ranking AS
SELECT r.segment_id, s.road_index, s.km_from, s.km_to, s.category,
       r.point_rank, r.mean_rank, r.p_top_5, r.confidence,
       c.defectiveness_pct, c.screen_class, c.repair_type, c.deadline_days,
       cr.crit_run_id, cr.weight_route, cr.v_param, cr.created_at
FROM criticality_results r
JOIN criticality_runs cr ON cr.crit_run_id = r.crit_run_id
JOIN segments s          ON s.segment_id  = r.segment_id
LEFT JOIN segment_conditions c
       ON c.segment_id = r.segment_id AND c.run_id = cr.run_id
WHERE cr.crit_run_id = (SELECT crit_run_id FROM criticality_runs
                        ORDER BY created_at DESC LIMIT 1);

"""Kernlogik der LoRA-Dataset-GUI.

Module:
    project    – Projektordner und SQLite-Zugriff
    importer   – Ordner-Scan, Hashing, Thumbnails
    dedupe     – Hash- und Embedding-Dedupe, Clustering
    quality    – Schärfe, Auflösung, Belichtung
    vlm_client – OpenAI-kompatibler Client (echter + Mock), Retries
    rating     – VLM-Bewertung + Gesamtentscheidung
    captioning – Caption-Generierung + Nachbearbeitung
    export     – Export als Bild/`.txt`-Paare + Manifest
    jobs       – Hintergrund-Job-Runner mit Fortschritt/Abbruch/Resume
"""
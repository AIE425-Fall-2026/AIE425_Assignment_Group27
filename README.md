# AIE425 — Intelligent Recommender Systems: Assignment 1
**Group 27 | Fall 2026–2027 | Neighborhood & Clustering-Based Collaborative Filtering**

## Group Roster & Track Ownership

| Role | Full Name | Student ID | Assigned Track & Scope |
| :--- | :--- | :--- | :--- |
| Team Leader | Omar Ahmed | 222200019 | **Track B:** Section 1 Part 2; Section 3 Part 2 |
| Member 2 | Ahmed Elsayed | 222100036 | **Track C:** Section 2 Part 1; Section 3 Part 1 |
| Member 3 | Mahmoud Abdallah | 223102112 | **Track A:** Section 1 Part 1; Section 3 Part 3 |

**Track D (Shared by All Members):** Section 2 Part 2 (Item-Based CF), Section 3 Part 4 (Final Engineering Decision), cross-section integration, verification, and automated report generation.

---

## Repository Organization

```text
AIE425-Assignment-Group27/
├── dataset/
│   ├── ratings.dat
│   ├── movies.dat
│   ├── users.dat
│   └── README
├── section1_statistical_analysis/
│   ├── part1/                         # Track A: Rating distribution & user behavior
│   └── part2/                         # Track B: Co-rating overlap & cosine reliability
├── section2_neighborhood_cf/
│   ├── user_based/                    # Track C: User-based CF & significance weighting
│   ├── item_based/                    # Track D: Adjusted cosine item-based CF
│   └── significance_weighting/        # Track D: Significance weighting module directory
├── section3_clustering_cf/
│   ├── kmeans/                        # Track C: From-scratch K-means++ & cluster CF
│   ├── neighbor_preservation/         # Track B: NP@10 & boundary relaxation
│   ├── complexity/                    # Track A: Theoretical vs. measured complexity
│   └── section3_part4_final_decision.py  # Track D: Unified architecture comparison
├── utils/                             # Shared data loading & similarity helpers
├── results/                           # Saved splits, CSV tables, plots & logs
├── report/
│   ├── AIE425_Assignment1_Group27_Report.docx
│   └── AIE425_Assignment1_Group27_Report.pdf
├── generate_report_extras.py          # Track D: Supplementary CSV extractor for report
├── build_report.py                    # Track D: Spec-compliant DOCX + PDF builder
├── requirements.txt
└── README.md
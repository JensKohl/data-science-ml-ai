# Verifizierte Primärquellen: Vorlesung 01 (Einführung & Übersicht)

Alle unten aufgeführten Quellen wurden im Rahmen von Schritt A direkt auf den jeweiligen Primärseiten bzw. Original-PDFs verifiziert (Datum: 2026-12-13).

1. **Domingos (2012) — `domingos2012`** *(Direkt im Original-PDF verifiziert)*
   - URL: https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf
   - *Communications of the ACM*, Vol. 55, No. 10, pp. 78–87, DOI: `10.1145/2347736.2347755`
   - **Verifiziertes Originalzitat (S. 85, Spalte 1, Abschnitt „More Data Beats a Cleverer Algorithm“):**
     „As a rule of thumb, a dumb algorithm with lots and lots of data beats a clever one with modest amounts of it.“
2. **Banko & Brill (2001) — `banko2001`** *(Direkt auf ACL Anthology verifiziert)*
   - URL: https://aclanthology.org/P01-1005/
   - *Proceedings of the 39th Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 26–33, DOI: `10.3115/1073012.1073017`
3. **Silver et al. (2016) — `silver2016alphago`** *(Direkt auf nature.com verifiziert)*
   - URL: https://www.nature.com/articles/nature16961
   - *Nature*, Vol. 529, Issue 7587, pp. 484–489, DOI: `10.1038/nature16961`
4. **Jumper et al. (2021) — `jumper2021alphafold`** *(Direkt auf nature.com verifiziert)*
   - URL: https://www.nature.com/articles/s41586-021-03819-2
   - *Nature*, Vol. 596, Issue 7873, pp. 583–589, DOI: `10.1038/s41586-021-03819-2`
5. **Covington, Adams & Sargin (2016) — `covington2016youtube`** *(Direkt auf research.google verifiziert)*
   - URL: https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/
   - *Proceedings of the 10th ACM Conference on Recommender Systems (RecSys)*, 2016.
   - Zweistufiges Muster: Deep Candidate Generation (Millionen Videos → wenige hundert) + Deep Ranking.
6. **Vorotilov & Shugaepov (2023) — `meta2023instagram`** *(Direkt auf engineering.fb.com verifiziert)*
   - URL: https://engineering.fb.com/2023/08/09/ml-applications/scaling-instagram-explore-recommendations-system/
   - *Engineering at Meta*, 9. August 2023.
   - 4-stufige Pipeline: Retrieval (Two-Tower NN + Embeddings + ANN) → First-Stage Ranking (distilliertes Two-Tower NN) → Second-Stage Ranking (MTML-Modell mit gewichtetem Expected Value Model aus $P(\text{click})$, $P(\text{like})$, $-P(\text{see less})$) → Final Reranking (Integrity/Safety + Vielfalt).
7. **Hoffmann et al. (2022, Chinchilla) — `hoffmann2022chinchilla`** *(arXiv:2203.15556, DOI: `10.48550/arXiv.2203.15556`)*
   - URL: https://arxiv.org/abs/2203.15556
   - Kernaussage (Abstract): Für rechenoptimales Training sollten Modellgröße und Tokenzahl gleichmäßig skalieren (bei jeder Verdopplung der Modellgröße auch Verdopplung der Trainingstokens).
8. **GraphCast (Lam et al., 2023) — `lam2023graphcast`** *(Direkt auf arxiv.org/abs/2212.12794 verifiziert)*
   - URL: https://arxiv.org/abs/2212.12794 (DOI: `10.48550/arXiv.2212.12794`)
   - Globale 10-Tage-Wettervorhersage (0,25° Auflösung, hunderte Variablen) in unter 1 Minute; übertrifft klassische operationelle deterministische Systeme (die numerische atmosphärische Strömungsgleichungen / Navier-Stokes-Gleichungen lösen) bei 90 % von 1.380 Zielgrößen.
9. **AlphaEvolve (Novikov et al., 2025) — `novikov2025alphaevolve`** *(Direkt auf arxiv.org/abs/2506.13131 verifiziert)*
   - URL: https://arxiv.org/abs/2506.13131 (DOI: `10.48550/arXiv.2506.13131`)
   - Evolutionärer LLM-Coding-Agent für Rechenzentrums-Scheduling, Hardware-Schaltkreise und offene algorithmische Probleme.
10. **Lehrbuch-Verweise (Tier 2, Paraphrase ohne wörtliches Zitat):**
   - Kleppmann (2017): *Designing Data-Intensive Applications*, O'Reilly (ISBN 978-1-449-37332-0) — `kleppmann2017`
   - Gröner & Heinecke (2020): *Kollege KI*, Springer Gabler — nur als weiterführender deutschsprachiger Einstieg.
   - Tom Goodwin (2015, Uber/Facebook/Alibaba/Airbnb): Falls als wörtliches Zitat gewünscht → als `[ZITAT-PRÜFEN]` markieren oder frei auf Deutsch paraphrasieren (Standard: sachliche Paraphrase der Plattform-Ökonomie ohne unverified Zitat).

# Projekt: Computational Attack on Dubin-Peled Conjecture (arXiv:2612.01128v2)

## 1. Cel badania i definicje matematyczne
Szukamy kontrprzykładu (lub wyznaczamy granicę weryfikacji dla małych n) dla hipotezy Orena Dubina i Yuvala Peleda (grudzień 2026) dla wymiaru d = 3:
> Każdy graf minimalnie 3-sztywny na n >= 4 wierzchołkach, którego KAŻDE zanurzenie w położeniu ogólnym w R^3 jest nieskończenie sztywne, jest K5-słabo nasycony.

### Ścisłe warunki (NIE WOLNO ICH UPRASZCZAĆ):
1. **Minimalna 3-sztywność:** Graf G=(V,E) ma |V|=n, |E|=3n-6, jest 3-spójny wierzchołkowo, a jego macierz sztywności R(G, p) o wymiarach (3n-6) x 3n ma rząd rank(R) = 3n-6 dla losowych współrzędnych p w R^(3n).
2. **Brak K5-słabego nasycenia:** Iteracyjne dodawanie krawędzi uv (gdy niepołączone wierzchołki u, v mają co najmniej 3 wspólnych sąsiadów tworzących trójkąt K3) zatrzymuje się przed osiągnięciem grafu pełnego K_n.
3. **Położenie ogólne (General Position) w R^3:** Żadne 4 wierzchołki nie leżą na jednej płaszczyźnie (wszystkie wyznaczniki 4x4 objętości czworościanów są niezerowe).
4. **KRYTYCZNY TEST REGRESYJNY (Oktaedr, n=6, |E|=12):**
   - Oktaedr spełnia warunki (1) i (2), więc musi przejść przez filtr kandydatów.
   - Oktaedr NIE JEST kontrprzykładem, ponieważ istnieją giętkie oktaedry Bricarda w położeniu ogólnym (bez współpłaszczyznowych czwórek), dla których rank(R(G, p)) < 12. Moduł poszukiwania giętkości musi znaleźć takie zanurzenie i odrzucić oktaedr.

## 2. Architektura repozytorium
- `src/rigidity.py` — budowa macierzy sztywności R(G, p), obliczanie najmniejszej wartości osobliwej sigma_min (SVD) oraz minimalnej objętości czworościanów dla wszystkich czwórek.
- `src/saturation.py` — dokładny algorytm K5-słabego nasycenia.
- `src/generators.py` — generowanie unikalnych grafów 3-sztywnych (atlas dla n <= 7, operacje Henneberga typu I i II w R^3 dla n >= 8).
- `src/flex_search.py` — wielokrotny start (multistart) optymalizacji numerycznej (scipy.optimize) szukającej giętkiego zanurzenia w położeniu ogólnym.
- `tests/test_octahedron.py` — test wzorcowy weryfikujący oktaedr (n=6) i giętki oktaedr Bricarda.
- `verify_counterexample.py` — całkowicie niezależny skrypt weryfikujący (w tym symbolicznie przez sympy).

## 3. Zasady inżynierskie (Karpathy-Style Coding Discipline)
1. **Najpierw myśl i pytaj, potem koduj:** Jeśli którekolwiek założenie matematyczne lub parametry optymalizacji są niejasne, wypisz je i zapytaj przed napisaniem kodu. Nie zgaduj.
2. **Minimum kodu (Surgical Simplicity):** Pisz czyste, płaskie funkcje w numpy, scipy i networkx. Zero zbędnych klas fabrykujących, abstrakcyjnych wrapperów ani nadmiarowych plików.
3. **Brak cichych zmian (No Drive-By Edits):** Modyfikuj wyłącznie pliki wskazane w bieżącym zadaniu. Nie refaktoryzuj działającego kodu z poprzednich kroków bez wyraźnego polecenia.
4. **Weryfikacja oparta na celu (Goal-Driven Execution):** Definiuj mierzalny warunek sukcesu (np. "pytest przechodzi na zielono, sigma_min < 1e-10, minimalna objętość czworościanu > 1e-3").

## 4. Workflow pracy (Superpowers TDD Protocol)
1. **Planowanie:** Przed napisaniem każdego modułu rozbij zadanie na małe kroki i zapisz krótki plan.
2. **Red-Green-Refactor (Ścisłe TDD):**
   - **RED:** Najpierw napisz test w `tests/` (np. `test_octahedron.py`) i uruchom `.venv/Scripts/pytest.exe`, potwierdzając, że test nie przechodzi.
   - **GREEN:** Napisz minimalny kod w `src/`, który sprawia, że test przechodzi.
   - **REFACTOR:** Uporządkuj kod i ponownie uruchom `.venv/Scripts/pytest.exe`.
3. **Zasada Pythona:** Zawsze uruchamiaj skrypty i testy używając interpretera z lokalnego środowiska wirtualnego: `.venv/Scripts/python.exe` oraz `.venv/Scripts/pytest.exe`.
4. **Zakaz przedwczesnych ogłoszeń:** Nigdy nie ogłaszaj znalezienia kontrprzykładu przed uruchomieniem 500 restartów optymalizacji numerycznej oraz weryfikacji symbolicznej w SymPy.

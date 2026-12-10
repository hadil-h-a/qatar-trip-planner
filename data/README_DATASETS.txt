README_DATASETS - Qatar Trip Planner (mini-projet Data Mining)

Etat des 4 fichiers (a recopier dans le README du depot GitHub) :

1. evenements.csv  -> DONNEES REELLES, 32 matchs de la Coupe arabe 2025.
   Sources : calendrier Al Jazeera (27/11/2025) et page Wikipedia "2025 FIFA Arab Cup".
   Quarts et demi-finales : equipes non renseignees (a completer). Prix des billets : colonne vide.

2. lieux_doha.csv -> 23 lieux reels de Doha et alentours.
   Coordonnees GPS APPROXIMATIVES (a verifier sur Google Maps, +-500 m).
   Scores 0-10 et cout = ESTIMATION INITIALE, a valider avec le sondage ou une moyenne d'avis.

3. hotels.csv -> 21 hotels reels (noms trouves dans des resultats de recherche : Hotels.com, Booking, Trip.com, Marriott).
   Prix : 3 REELS (marriott.com, 'a partir de', date de sejour non precisee), 18 ESTIMES.
   Coordonnees = centre approximatif de la zone.

4. profils_voyageurs.csv -> 150 profils SIMULES (colonne simule = 1) par src/simulate_survey.py (graine 42).
   3 profils latents + budget = relation lineaire (type, duree, interets, age) + bruit : les metriques
   de regression sur ces donnees ne prouvent rien sur le monde reel.
   A REMPLACER ou COMPLETER par de vraies reponses (Google Forms, 50 minimum) pour les resultats finaux.

Regle : ne jamais presenter les valeurs estimees ou simulees comme des donnees reelles.

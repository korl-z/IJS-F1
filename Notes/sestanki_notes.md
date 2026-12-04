\-sestanki srede ob: 11:00



Sestanek sredi septembra idk

\-porcunaj se na drugin nacin - double komutatorji za vse variante?

\-latex file z vsem napredkom



\-N\_k >> 1 needed za dobro resolucijo, ker delta(dE\\pm \\omega)

\-Euler nestabilen

\-time constraints, cudna konvergenca, plateus





\-risi gamme, G, posebej vse faktorje

\-samo intraband in spremeni disperizijo z flat, in v sqrt(...), dodaj se interband transitione v navadni bazi in poglej kaj se spremeni s tremi fonon amplitudami

\-poglej diskretizacijo energije in grida za delte





Sestanek 30.9.

\- poglrj ce lah v kartezicnem in drugem sistemu konvergiras za eno tocko za veliko mrezo

\- tocno poracunaj vse disperzije, phonon, photon, fix coupling,



Sestanek 21.10.

\- dipoli preveri literaturo, eq 124

\- Toyama preveri  O(A^2)

\- geometrija narisi sliko - setp, model mateirala (minimal),

\- numericno preveri n=1 (simplekticnost)

\- enote za c pretvorba

\- n(epsilon) risi, ne n(k)



vprasanja:

\-ce imamo fonone in fotone hkrati, a bi morali upostevati tudi sklopitve phonon-photon-electron?

\-kako pridejo dipoli v drugi red notri?

~~-dipoli prakticno ne prispevajo, / ne lomijo simetrije za q->0.~~

~~-za p\_x orbitale je hopping integral anizotropen...~~

~~analiticna limita za q->0 fotoni in analiticna limita za fonone okoli c\~0.??~~





Sestanek 28.10.

\-surface phonon polariton, STO

\-tb, approx with parabolas: energy scales: Delta (gap), scale for particles and holes scattering (alpha/beta, epsilon\_F), + length scale k\_alpha (kjer disperzija seka), another scale for k\_B T\_photons with another k\_L length scale (bath T = cutoff, omega\_c \~ k\_B T  >> Delta, da zagotovis interband, also Delta >> epsilon\_F)

\-eq 8: check the rotation term for my quasiparticles

\-d\_t n\_k = 0, ce q>q\_cuftoff, finer grid

\-introduce a cutoff, prevedi na int po energiji, s cutoffom->delta



vprasanja/opazke:

~~-za Delta\_0<<t\_a, je dosegljivo v BCS rezimu. Problem postane v BEC, kjer je delta tezko zelo majhna / ade na 0 abruptly.~~

~~-fix crit temp solver okoli BEC rezima, za majhne T\_c.!!! (eu\_unified.py)~~

~~-v BEC rezimu, je za T\_C\~nekaj 100K potreben delta\_0\~1e-26, ni prakticno izvedljivo, i.e. vsi delta\_0\~100K so zelo stabilni, z visoko T\_c, ker je cutoff \~nekaj T\_c, zna bit to problem. -> kvazidelci ne formajo tight ringa v reemergent fazi, samo v BEC fazi so skupaj v sredini BZ, pa še to ne zelo~~

~~-kaj če bi: 1. vzeli samo irreducible triangle, dipole dali v z ravnino in meli s, u koodrinati v obrezanem primeru?~~

~~-najprej napiši enačbe in setup za dipole v z ravnini. -  a vzorec v resonatorju ne pokvari disperzije?~~

\-explain novi Picard, kako sploh dolocih kdaj konvergira.

~~-dodaj fononi rates analiticno~~

\-~~preglej tocno, kak je scaling za fonon/foton coupling~~

\-~~plot Gamma ph, phot vs xi v okolici k=0 in v okolici E\_f (xi = 0) za BCS case in primerjaj ratios.  -> looks like da so rates independent of u v tem rezimu za velik n\_k, torej lah sam n(s) plotas~~





Sestanek 25. 11. 

* \-T-fon=0, exp(-delta /Tfon) ratio lah gre proti ena, T\_fot hot (BEC)
* \-m vs T:\_foton za razlicne kopeli (prod bath included) (BEC)
* \-length gauge H\_egamma za cavity
* \-fix vse ostalo, tune omega\_inf za SPP, da dobis mofgoce BEC rep. 
* \-ratio offdiag elementi rho:gg' / sig\_gg' 423


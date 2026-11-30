###################################################################
## Modele lineaire mixte : effet de la meteo sur les PM2.5       ##
## Donnees : d6, data/pm25/pm25.rds (download_traitement_pm25.R) ##
###################################################################
## Repertoire de travail : la racine du repo urban-tree-planting-quebec
## setwd("~/urban-tree-planting-quebec")
if (!require("lmerTest")) install.packages("lmerTest")
library("lmerTest")


##############################################
## Donnees                                  ##
##############################################
d <- as.data.frame(readRDS("data/pm25/pm25.rds"))
d <- d[!is.na(d$log.precip), ]                # 9 jours sans pluie mesuree
d$y <- log(d$pm25 + 1)
d$type_instrument <- factor(d$type_instrument, levels = c("citoyen", "experimental", "officiel"))

## Meteo centree : les pentes restent en degC, % et km/h, et les effets
## de saison et d'instrument sont lus a meteo moyenne.
## La pluie n'est pas centree (log.precip = 0 : jour sans pluie).
d$temp.c <- d$temp_moy - mean(d$temp_moy)
d$hr.c <- d$hr_moy - mean(d$hr_moy)
d$vent.c <- d$vent_moy - mean(d$vent_moy)
c(temperature = mean(d$temp_moy), humidite = mean(d$hr_moy), vent = mean(d$vent_moy))

## Effet aleatoire du jour avec une variance differente par saison
## (chaque jour appartient a une seule saison)
jour.par.saison <- ~ (0 + dummy(saison, "hiver") | jour) + (0 + dummy(saison, "printemps") | jour) +
                     (0 + dummy(saison, "ete") | jour) + (0 + dummy(saison, "automne") | jour)


##############################################
## Selection des effets fixes (backward)    ##
##############################################
## Modele de depart : toute la meteo en interaction avec la saison
modele.complet <- lmer(update(jour.par.saison,
                              y ~ (temp.c + hr.c + vent.c + log.precip) * saison
                              + hr.c:type_instrument + jour.semaine + type_instrument
                              + (1 | site) + .), data = d, REML = TRUE)

## Elimination pas a pas des termes non significatifs (tests F)
## Retires : pluie x saison, pluie, jour de la semaine, vent x saison
## (les avertissements de convergence viennent des modeles intermediaires de step,
##  pas du modele final)
step(modele.complet, reduce.random = FALSE)$fixed

## Choix retenu : on retire pluie x saison, vent x saison et le jour de la semaine,
## mais on garde la pluie comme variable de controle (effet de lavage connu)


##############################################
## Modele final                             ##
##############################################
modele <- lmer(update(jour.par.saison,
                      y ~ (temp.c + hr.c) * saison + vent.c + log.precip
                      + hr.c:type_instrument + type_instrument
                      + (1 | site) + .), data = d, REML = TRUE)
summary(modele)

beta.chapeau <- fixef(modele)
var.beta.chapeau <- vcov(modele)
VarCorr(modele)                               # ecarts-types : jour (par saison), site, residu


##############################################
## Tests sur les effets aleatoires          ##
##############################################
## Meme modele avec une seule variance pour le jour
modele.1 <- update(modele, . ~ . - (0 + dummy(saison, "hiver") | jour)
                   - (0 + dummy(saison, "printemps") | jour) - (0 + dummy(saison, "ete") | jour)
                   - (0 + dummy(saison, "automne") | jour) + (1 | jour))

## H0 : meme variance de jour dans les 4 saisons (4 variances contre 1 : 3 dl)
TRV <- as.numeric(2 * (logLik(modele) - logLik(modele.1)))
TRV; pchisq(TRV, df = 3, lower.tail = FALSE)

## H0 : sigma2_site = 0 (valeur a la frontiere : p-valeur / 2)
modele.sans.site <- update(modele.1, . ~ . - (1 | site))
TRV <- as.numeric(2 * (logLik(modele.1) - logLik(modele.sans.site)))
TRV; pchisq(TRV, df = 1, lower.tail = FALSE) / 2

## H0 : sigma2_jour = 0
modele.sans.jour <- update(modele.1, . ~ . - (1 | jour))
TRV <- as.numeric(2 * (logLik(modele.1) - logLik(modele.sans.jour)))
TRV; pchisq(TRV, df = 1, lower.tail = FALSE) / 2


##############################################
## Tests sur les effets fixes               ##
##############################################
## Matrice C : une ligne par coefficient teste
matrice.C <- function(noms) {
  C <- matrix(0, length(noms), length(beta.chapeau), dimnames = list(noms, names(beta.chapeau)))
  C[cbind(noms, noms)] <- 1
  C
}

## H0 : l'effet de la temperature est le meme dans les 4 saisons
contest(modele, matrice.C(grep("^temp.c:saison", names(beta.chapeau), value = TRUE)))

## H0 : l'effet de l'humidite est le meme dans les 4 saisons
contest(modele, matrice.C(grep("^hr.c:saison", names(beta.chapeau), value = TRUE)))

## H0 : l'effet de l'humidite est le meme pour tous les types d'instrument
contest(modele, matrice.C(grep("^hr.c:type", names(beta.chapeau), value = TRUE)))

## H0 : la meteo n'a aucun effet (tous les termes meteo = 0)
contest(modele, matrice.C(grep("temp.c|hr.c|vent.c|log.precip", names(beta.chapeau), value = TRUE)))


##############################################
## Effets de la meteo                       ##
##############################################
## Temperature et humidite : effet en hiver = beta ; autre saison = beta + interaction
## (humidite : pour les capteurs citoyens)
## Vent et pluie : un seul effet pour toute l'annee
## Avec y = log(pm25 + 1), 100 * (exp(effet) - 1) = variation en % pour +1 unite
effets <- NULL
for (v in c("temp.c", "hr.c", "vent.c", "log.precip")) {
  saisons <- if (v %in% c("temp.c", "hr.c")) levels(d$saison) else "annee"
  for (s in saisons) {
    C <- matrix(0, 1, length(beta.chapeau), dimnames = list(NULL, names(beta.chapeau)))
    C[1, v] <- 1
    if (!s %in% c("hiver", "annee")) C[1, paste0(v, ":saison", s)] <- 1
    test <- contest(modele, C, joint = FALSE)
    effets <- rbind(effets, data.frame(variable = v, saison = s,
                                       estimation = test$Estimate, erreur.type = test$`Std. Error`,
                                       p.valeur = test$`Pr(>|t|)`,
                                       variation.pct = 100 * (exp(test$Estimate) - 1)))
  }
}
effets


##############################################
## Effets aleatoires predits                ##
##############################################
b.site <- ranef(modele)$site[, 1]
b.jour <- rowSums(ranef(modele)$jour)         # un seul terme non nul par jour (sa saison)
jours <- as.Date(rownames(ranef(modele)$jour))

par(mfrow = c(1, 2))
qqnorm(b.site, main = "Effets aleatoires des sites"); qqline(b.site)
qqnorm(b.jour, main = "Effets aleatoires des jours"); qqline(b.jour)

## Jours consecutifs : correlation des effets de jour
par(mfrow = c(1, 1))
acf(b.jour[order(jours)], main = "Autocorrelation des effets de jour")


##############################################
## Residus                                  ##
##############################################
## Au chap. 9, on utilise redres::compute_redres. Avec 14 000 lignes, redres
## construit la matrice V complete (14 000 x 14 000) et ne finit pas.
## On calcule donc les residus standardises directement :
##   marginal     : (y - X beta.chapeau) / sqrt(sigma2.site + sigma2.jour(saison) + sigma2)
##   conditionnel : (y - prediction avec b.site et b.jour) / sigma
## (on neglige l'incertitude sur beta et b, tres faible avec autant de donnees)
composantes <- as.data.frame(VarCorr(modele))
sigma2 <- sigma(modele)^2
sigma2.site <- composantes$vcov[composantes$grp == "site"]
sigma2.jour <- composantes$vcov[grep("^jour", composantes$grp)]
names(sigma2.jour) <- sub('.*"(.*)".*', "\\1", composantes$var1[grep("^jour", composantes$grp)])

d$predites.marg <- predict(modele, re.form = NA)
d$predites <- fitted(modele)
d$res.marg <- (d$y - d$predites.marg) / sqrt(sigma2.site + sigma2.jour[as.character(d$saison)] + sigma2)
d$res.cond <- (d$y - d$predites) / sigma(modele)

par(mfrow = c(1, 2))
hist(d$res.marg, freq = FALSE, breaks = 50, main = "Residus studentises marginaux", xlab = "")
curve(dnorm(x), add = TRUE, col = "red")
hist(d$res.cond, freq = FALSE, breaks = 50, main = "Residus studentises conditionnels", xlab = "")
curve(dnorm(x), add = TRUE, col = "red")

par(mfrow = c(1, 1))
plot(d$predites, d$res.cond, pch = 19, cex = 0.3,
     xlab = "Valeurs predites", ylab = "Residus studentises conditionnels")
abline(h = c(-1.96, 0, 1.96), lty = c(2, 1, 2), col = "red")
mean(abs(d$res.cond) > 1.96)                  # environ 5 % attendus

par(mfrow = c(1, 2))
boxplot(res.cond ~ saison, data = d, main = "Residus par saison")
boxplot(res.cond ~ type_instrument, data = d, main = "Residus par type d'instrument")


##############################################
## Analyse de sensibilite                   ##
##############################################
## Sans les jours d'episode regional (feux de foret, inversions)
modele.sans.episodes <- update(modele, data = d[!d$episode.regional, ])
round(cbind(avec = fixef(modele), sans.episodes = fixef(modele.sans.episodes)), 4)

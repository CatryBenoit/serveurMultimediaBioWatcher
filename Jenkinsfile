// Serveur multimédia BioWatcher : compilation, tests, paquet Python.
// L'agent Jenkins de l'IUT n'a pas Docker : l'image est construite sur le serveur de déploiement.
// Prérequis sur l'agent : python3 (3.10 ou plus).
pipeline {
    agent any

    options {
        timeout(time: 20, unit: 'MINUTES')
        disableConcurrentBuilds()
    }

    environment {
        // chemin du workspace avec des espaces : toujours entre guillemets,
        // et toujours "python -m ..." (pas les scripts de .venv/bin)
        PY = "${env.WORKSPACE}/.venv/bin/python"
        PROXY = 'http://proxy-web.univ-fcomte.fr:3128'
    }

    stages {
        stage('Préparation') {
            steps {
                sh 'python3 --version'
                // pas de paquet python3-venv sur l'agent : environnement sans pip, puis pip installé à part
                sh 'python3 -m venv --clear --without-pip .venv'
                // proxy seulement ici : les tests parlent à localhost et ne doivent pas passer par lui
                withEnv(["http_proxy=${env.PROXY}", "https_proxy=${env.PROXY}"]) {
                    sh '''"$PY" -c "import urllib.request as u; u.urlretrieve('https://bootstrap.pypa.io/get-pip.py', '.venv/get-pip.py')" '''
                    sh '"$PY" .venv/get-pip.py --no-cache-dir'
                    // processeur de l'agent sans x86-64-v2 : NumPy 2.4 et plus ne s'y charge pas
                    sh 'cd serveur && "$PY" -m pip install --no-cache-dir "numpy<2.4" -e ".[test]"'
                }
            }
        }
        stage('Compilation') {
            steps {
                sh 'cd serveur && "$PY" -m compileall -q mediaserver tools tests'
            }
        }
        stage('Tests') {
            steps {
                sh 'cd serveur && "$PY" -m pytest -q --junitxml=report.xml'
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'serveur/report.xml'
                }
            }
        }
        stage('Tests d\'acceptation') {
            steps {
                sh 'cd serveur && rm -rf rapports-acceptation && "$PY" -m behave --format progress --junit --junit-directory rapports-acceptation'
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'serveur/rapports-acceptation/*.xml'
                }
            }
        }
        stage('Paquet') {
            steps {
                sh 'rm -rf dist'
                withEnv(["http_proxy=${env.PROXY}", "https_proxy=${env.PROXY}"]) {
                    sh '"$PY" -m pip wheel --no-cache-dir --no-deps -w dist ./serveur'
                }
                archiveArtifacts artifacts: 'dist/*.whl', fingerprint: true
            }
        }
    }

    post {
        // nettoyage : toujours exécuté en dernier, même si le build échoue
        cleanup {
            sh 'git clean -ffdxq'
        }
    }
}

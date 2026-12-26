// Serveur multimédia BioWatcher : compilation, tests, paquet Python.
// L'agent Jenkins de l'IUT n'a pas Docker : l'image est construite sur le serveur de déploiement.
// Prérequis sur l'agent : python3 avec le module venv.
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
                sh 'python3 -m venv --clear .venv'
                // proxy seulement ici : les tests parlent à localhost et ne doivent pas passer par lui
                withEnv(["http_proxy=${env.PROXY}", "https_proxy=${env.PROXY}"]) {
                    sh 'cd serveur && "$PY" -m pip install --no-cache-dir -e ".[test]"'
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
}

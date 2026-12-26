// Serveur multimédia BioWatcher : compilation, tests, image Docker.
// Prérequis sur l'agent Jenkins : la commande docker.
pipeline {
    agent any

    options {
        timeout(time: 20, unit: 'MINUTES')
        disableConcurrentBuilds()
    }

    environment {
        IMAGE = "biowatcher-media:${env.BUILD_NUMBER}"
        TEST_IMAGE = "biowatcher-media-test:${env.BUILD_NUMBER}"
        TEST_BOX = "biowatcher-media-test-${env.BUILD_NUMBER}"
        SMOKE_BOX = "biowatcher-media-smoke-${env.BUILD_NUMBER}"
    }

    stages {
        stage('Préparation') {
            steps {
                sh 'docker version'
                sh 'docker build -f ci/Dockerfile.test -t "$TEST_IMAGE" .'
            }
        }
        stage('Compilation') {
            steps {
                sh 'docker run --rm "$TEST_IMAGE" python -m compileall -q mediaserver tools tests'
            }
        }
        stage('Tests') {
            steps {
                sh 'docker run --name "$TEST_BOX" "$TEST_IMAGE" python -m pytest -q --junitxml=/tmp/report.xml'
            }
            post {
                always {
                    sh 'docker cp "$TEST_BOX:/tmp/report.xml" report.xml || true'
                    junit allowEmptyResults: true, testResults: 'report.xml'
                }
            }
        }
        stage('Image Docker') {
            steps {
                sh 'docker build -t "$IMAGE" serveur'
            }
        }
        stage('Démarrage') {
            steps {
                sh 'docker run -d --name "$SMOKE_BOX" -e MEDIA_DEMO=1 "$IMAGE"'
                sh '''
                    for i in $(seq 1 20); do
                        docker exec "$SMOKE_BOX" python -c "import socket; socket.create_connection(('127.0.0.1', 8765), 2)" 2>/dev/null && exit 0
                        sleep 1
                    done
                    docker logs "$SMOKE_BOX"
                    exit 1
                '''
            }
        }
    }

    post {
        always {
            sh 'docker rm -f "$TEST_BOX" "$SMOKE_BOX" || true'
            sh 'docker rmi "$TEST_IMAGE" "$IMAGE" || true'
        }
    }
}

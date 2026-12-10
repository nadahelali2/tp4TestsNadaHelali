package ma.emsi.nadahelali.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.util.List;
import java.util.Scanner;

public class RagNaif {

    public static void main(String[] args) {

        String cle = System.getenv("GEMINI_KEY");

        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(cle)
                .modelName("gemini-3.5-flash-lite")
                .logRequests(true)
                .logResponses(true)
                .build();

        // Phase 1 : ingestion du document

        DocumentParser documentParser =
                new ApacheTikaDocumentParser();

        Document document = ClassPathDocumentLoader.loadDocument(
                "rag.pdf", documentParser);

        // Configuration initiale : recursive(300, 20)
        // Nouvelle configuration pour améliorer les réponses

        DocumentSplitter splitter =
                DocumentSplitters.recursive(600, 50);

        List<TextSegment> segments = splitter.split(document);

        EmbeddingModel embeddingModel =
                new AllMiniLmL6V2EmbeddingModel();

        Response<List<Embedding>> response =
                embeddingModel.embedAll(segments);

        List<Embedding> listeEmbedding = response.content();

        EmbeddingStore<TextSegment> embeddingStore =
                new InMemoryEmbeddingStore<>();

        embeddingStore.addAll(listeEmbedding, segments);

        // Affichage des segments enregistrés

        System.out.println("Segments enregistrés :");

        for (TextSegment segment : segments) {
            System.out.println(segment.text());
        }

        System.out.println("Nombre de segments : " + segments.size());

        // Phase 2 : récupération des informations
        // Configuration initiale : maxResults(2)

        ContentRetriever contentRetriever =
                EmbeddingStoreContentRetriever.builder()
                        .embeddingStore(embeddingStore)
                        .embeddingModel(embeddingModel)
                        .maxResults(4)
                        .minScore(0.5)
                        .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .contentRetriever(contentRetriever)
                .build();

        conversationAvec(
                assistant,
                contentRetriever,
                embeddingModel,
                embeddingStore
        );
    }

    private static void conversationAvec(
            Assistant assistant,
            ContentRetriever contentRetriever,
            EmbeddingModel embeddingModel,
            EmbeddingStore<TextSegment> embeddingStore) {

        try (Scanner scanner = new Scanner(System.in)) {
            while (true) {
                System.out.println("==================================================");
                System.out.println("Posez votre question : ");
                String question = scanner.nextLine();

                if (question.isBlank()) {
                    continue;
                }

                System.out.println("==================================================");

                if ("fin".equalsIgnoreCase(question)) {
                    break;
                }

                // Affichage des segments retrouvés

                Query query = Query.from(question);

                List<Content> contenus =
                        contentRetriever.retrieve(query);

                System.out.println("Segments retrouvés :");

                for (Content contenu : contenus) {
                    System.out.println(contenu.textSegment().text());
                }

                // 1. Récupérer l'embedding de la question :

                Embedding embeddingQuestion =
                        embeddingModel.embed(question).content();

                // 2. Construire la requête de recherche des éléments pertinents

                EmbeddingSearchRequest embeddingSearchRequest =
                        EmbeddingSearchRequest.builder()
                                .queryEmbedding(embeddingQuestion)
                                .maxResults(4)
                                .minScore(0.5)
                                .build();

                // 3. Récupère les embeddings et segments les plus pertinents :

                EmbeddingSearchResult<TextSegment> embeddingSearchResult =
                        embeddingStore.search(embeddingSearchRequest);

                // 4. Affiche les segments avec leur score :

                System.out.println("Segments avec leur score :");

                for (EmbeddingMatch<TextSegment> match :
                        embeddingSearchResult.matches()) {

                    System.out.println("Segment : " + match.embedded()
                            + " avec le score : " + match.score());
                }

                String reponse = assistant.chat(question);
                System.out.println("Assistant : " + reponse);
                System.out.println("==================================================");
            }
        }
    }
}
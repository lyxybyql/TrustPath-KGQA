"""Natural-language vocabulary used by the LLM planner and retrieval encoder."""

from __future__ import annotations

from typing import Dict, Tuple


# Each entry maps a relation symbol to its traversal semantics.  The direction
# matters: MetaQA questions frequently start from an actor/director/year and
# therefore need the inverse of a KB relation stored movie-first.
RELATION_CATALOG: Dict[str, str] = {
    "directed_by": "movie -> its director(s)",
    "directed_by_inv": "director -> movies that person directed",
    "written_by": "movie -> its writer(s)/screenwriter(s)",
    "written_by_inv": "writer -> movies that person wrote",
    "starred_actors": "movie -> actors who starred in/acted in it",
    "starred_actors_inv": "actor -> movies they starred in/appeared in",
    "release_year": "movie -> its release year",
    "release_year_inv": "release year -> movies released in that year",
    "in_language": "movie -> its language(s)",
    "in_language_inv": "language -> movies in that language",
    "has_genre": "movie -> its genre(s)",
    "has_genre_inv": "genre -> movies belonging to that genre",
    "has_tags": "movie -> descriptive tags, keywords, or themes",
    "has_tags_inv": "tag/keyword/theme -> movies carrying that tag",
    "has_imdb_rating": "movie -> its IMDb rating",
    "has_imdb_rating_inv": "IMDb rating -> movies with that rating",
    "has_imdb_votes": "movie -> its IMDb vote count",
    "has_imdb_votes_inv": "IMDb vote count -> movies with that vote count",
}

RELATION_VERBALIZATIONS: Dict[str, Tuple[str, ...]] = {
    "directed_by": (
        "who directed the movie",
        "who is the director of the film",
        "the movie was directed by whom",
        "film director",
    ),
    "directed_by_inv": (
        "movies directed by this director",
        "which films did this person direct",
        "films this director made",
    ),
    "written_by": (
        "who wrote the movie",
        "who is the screenwriter of the film",
        "the writer of the movie",
    ),
    "written_by_inv": (
        "movies written by this writer",
        "which films did this screenwriter write",
        "films this writer wrote",
    ),
    "starred_actors": (
        "who acted in the movie",
        "who starred in the film",
        "actors in the cast of the movie",
    ),
    "starred_actors_inv": (
        "movies starred by this actor",
        "which films did this actor appear in",
        "movies this actor acted in",
    ),
    "release_year": (
        "what year was the movie released",
        "release year of the film",
        "when was the film released",
    ),
    "release_year_inv": (
        "movies released in this year",
        "films from this release year",
    ),
    "in_language": (
        "what language is the movie in",
        "the language of the film",
    ),
    "in_language_inv": (
        "movies in this language",
        "films that are in this language",
    ),
    "has_genre": (
        "what genre is the movie",
        "the genres of the film",
    ),
    "has_genre_inv": (
        "movies in this genre",
        "films that belong to this genre",
    ),
    "has_tags": (
        "what is the movie about",
        "describe the film with keywords and tags",
        "themes and tags of the movie",
    ),
    "has_tags_inv": (
        "movies with this tag or keyword",
        "films that have this theme",
    ),
    "has_imdb_rating": (
        "what is the IMDb rating of the movie",
        "film rating on IMDb",
    ),
    "has_imdb_rating_inv": (
        "movies with this IMDb rating",
    ),
    "has_imdb_votes": (
        "how many IMDb votes does the movie have",
        "IMDb vote count of the film",
    ),
    "has_imdb_votes_inv": (
        "movies with this IMDb vote count",
    ),
}

# Hand-written demonstrations for the few-shot planner prompt.  They are
# phrased independently of MetaQA's bracketed template and cover forward,
# inverse, and repeated-attribute (sharing) chains.
PLANNER_DEMONSTRATIONS = (
    (
        "who directed the film Inception",
        ["directed_by"],
    ),
    (
        "which movies did actor Tom Hanks star in",
        ["starred_actors_inv"],
    ),
    (
        "what genres are the movies directed by Jerry Lewis",
        ["directed_by_inv", "has_genre"],
    ),
    (
        "which movies did Tom Hanks and Rita Wilson appear in together, starting from Tom Hanks",
        ["starred_actors_inv", "starred_actors"],
    ),
    (
        "the movies that share a director with Catch Me If You Can were in which languages",
        ["directed_by", "directed_by_inv", "in_language"],
    ),
    (
        "who directed the movies written by the writer of the film She",
        ["written_by", "written_by_inv", "directed_by"],
    ),
)
